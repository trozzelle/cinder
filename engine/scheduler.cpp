/*
 * Cinder Stage 2b.1 / 2b.2: engine/scheduler.cpp
 *
 * DualGpuEngine orchestrating all 6 execution modes (single-metal, single-hip,
 * layer-split, expert-split, speculative [external & native MTP], prefill-decode)
 * plus single-cpu reference over ComputeBackend + Stage 2a libmacrdna_metal /
 * macrdna_metal_ring.
 */

#include "scheduler.h"
#include "dflash2_model.h"
#include "eagle3_model.h"
#include "glm5_model.h"
#include "mla_model.h"
#include "moe_grouping.h"
#include "prefill_kernels.h"
#include "prefix_cache.h"
#include "quant_format.h"
#include "rope_math.h"
#include "scope_lens.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <utility>
#include <vector>

namespace cinder {
namespace {

inline size_t align_up(size_t val, size_t align)
{
	return (val + align - 1u) & ~(align - 1u);
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

void append_pod(std::vector<uint8_t> &buf, const void *ptr, size_t nbytes)
{
	const auto *p = static_cast<const uint8_t *>(ptr);
	buf.insert(buf.end(), p, p + nbytes);
}

template <typename T>
void append_val(std::vector<uint8_t> &buf, const T &v)
{
	append_pod(buf, &v, sizeof(T));
}

void append_str(std::vector<uint8_t> &buf, const std::string &s)
{
	const uint32_t len = static_cast<uint32_t>(s.size());
	append_val(buf, len);
	if (!s.empty())
		append_pod(buf, s.data(), s.size());
}

std::string expand_tilde_path(const std::string &p)
{
	if (p.size() >= 2u && p[0] == '~' && p[1] == '/') {
		if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
			return std::string(home) + p.substr(1u);
	}
	return p;
}

/*
 * Fast, path-independent content fingerprint of a ModelStore (+ optional ModelConfig/Tokenizer).
 * Samples head/middle/tail of plane 0 for every tensor using format-agnostic TensorView metadata
 * and materialize_bundle() + weight_plane_byte_span() (ADR 0002), plus all forward-pass ModelConfig
 * and Tokenizer fields so late-layer fine-tunes/LoRAs and config variants never collide.
 */
Digest32 compute_store_fingerprint(const ModelStore &store,
				   const ModelConfig *cfg,
				   const Tokenizer *tok)
{
	std::vector<uint8_t> buf;
	buf.reserve(65536u);
	append_str(buf, "cinder:model-fp:v2");
	const uint64_t fsz = static_cast<uint64_t>(store.file_size());
	const uint64_t shc = static_cast<uint64_t>(store.shard_count());
	append_val(buf, fsz);
	append_val(buf, shc);

	struct TDesc {
		std::string name;
		TensorView  tv;
	};
	std::vector<TDesc> tensors;
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		tensors.push_back(TDesc{name, tv});
	});
	std::sort(tensors.begin(), tensors.end(), [](const TDesc &a, const TDesc &b) {
		return a.name < b.name;
	});
	const uint32_t nt = static_cast<uint32_t>(tensors.size());
	append_val(buf, nt);

	for (const auto &td : tensors) {
		append_str(buf, td.name);
		const uint32_t fmt  = static_cast<uint32_t>(td.tv.format);
		const uint32_t type = static_cast<uint32_t>(td.tv.type);
		const uint64_t tot  = static_cast<uint64_t>(td.tv.total_nbytes());
		append_val(buf, fmt);
		append_val(buf, type);
		append_val(buf, td.tv.dims[0]);
		append_val(buf, td.tv.dims[1]);
		append_val(buf, td.tv.dims[2]);
		append_val(buf, td.tv.dims[3]);
		append_val(buf, tot);
	}

	/* Sample head/mid/tail bytes from every raw storage source without
	 * materializing stacked experts or transformed weights into scratch. */
	struct SourceSample {
		std::string name;
		uint64_t    byte_count = 0u;
		uint8_t     bytes[192]{};
		uint8_t     len        = 0u;
	};
	std::vector<SourceSample> samples;
	samples.reserve(tensors.size());
	store.for_each_fingerprint_source([&](const std::string &name, const uint8_t *p, size_t len) {
		if (!p || len == 0u)
			return;
		SourceSample s;
		s.name       = name;
		s.byte_count = static_cast<uint64_t>(len);
		if (len <= 192u) {
			std::memcpy(s.bytes, p, len);
			s.len = static_cast<uint8_t>(len);
		} else {
			const size_t mid  = (len / 2u) - 32u;
			const size_t tail = len - 64u;
			std::memcpy(s.bytes, p, 64u);
			std::memcpy(s.bytes + 64u, p + mid, 64u);
			std::memcpy(s.bytes + 128u, p + tail, 64u);
			s.len = 192u;
		}
		samples.push_back(std::move(s));
	});
	std::sort(samples.begin(), samples.end(), [](const SourceSample &a, const SourceSample &b) {
		if (a.name != b.name)
			return a.name < b.name;
		return a.byte_count < b.byte_count;
	});
	const uint32_t ns = static_cast<uint32_t>(samples.size());
	append_val(buf, ns);
	for (const auto &s : samples) {
		append_str(buf, s.name);
		append_val(buf, s.byte_count);
		append_pod(buf, s.bytes, s.len);
	}

	if (cfg) {
		const uint32_t arch = static_cast<uint32_t>(cfg->arch);
		append_val(buf, arch);
		append_val(buf, cfg->vocab_size);
		append_val(buf, cfg->n_layers);
		append_val(buf, cfg->n_mtp_layers);
		append_val(buf, cfg->d_model);
		append_val(buf, cfg->d_ff);
		append_val(buf, cfg->n_heads);
		append_val(buf, cfg->n_kv_heads);
		append_val(buf, cfg->head_dim);
		append_val(buf, cfg->rotary_dim);
		append_val(buf, cfg->rms_eps);
		append_val(buf, cfg->rope_theta);
		const uint32_t flags = (cfg->rope_neox ? (1u << 0) : 0u) |
		                       (cfg->has_qkv_bias ? (1u << 1) : 0u) |
		                       (cfg->has_qk_norm ? (1u << 2) : 0u) |
		                       (cfg->has_attn_output_gate ? (1u << 3) : 0u) |
		                       (cfg->tied_embeddings ? (1u << 4) : 0u) |
		                       (cfg->ssm_gate_sigmoid ? (1u << 5) : 0u) |
		                       (cfg->ssm_v_head_interleaved ? (1u << 6) : 0u) |
		                       (cfg->has_shared_expert ? (1u << 7) : 0u) |
		                       (cfg->expert_weights_norm ? (1u << 8) : 0u) |
		                       (cfg->mla.mla_use_nope ? (1u << 9) : 0u) |
		                       (cfg->mla.rope_interleave ? (1u << 10) : 0u) |
		                       (cfg->norm_topk_prob ? (1u << 11) : 0u) |
		                       (cfg->moe_router_sigmoid ? (1u << 12) : 0u) |
		                       (cfg->has_router_bias ? (1u << 13) : 0u) |
		                       (cfg->glm5.dsa.always_select_tail ? (1u << 14) : 0u) |
		                       (cfg->glm5.dsa.compress ? (1u << 15) : 0u) |
		                       (cfg->glm5.dsa.rope_interleave ? (1u << 16) : 0u) |
		                       (cfg->glm5.dsa.share_for_mtp ? (1u << 17) : 0u) |
		                       (cfg->has_attn_sinks ? (1u << 18) : 0u) |
		                       (cfg->moe_softmax_after_topk ? (1u << 19) : 0u) |
		                       (cfg->moe_router_bias_pre_gate ? (1u << 20) : 0u) |
		                       (cfg->moe_gate_up_interleaved ? (1u << 21) : 0u) |
		                       (cfg->swa_is_chunked ? (1u << 22) : 0u) |
		                       (cfg->qk_norm_weightless ? (1u << 23) : 0u) |
		                       (cfg->attn_temp_nope_only ? (1u << 24) : 0u) |
		                       (cfg->moe_scale_input ? (1u << 25) : 0u) |
		                       (cfg->has_v_norm_weightless ? (1u << 26) : 0u) |
		                       (cfg->attention_k_eq_v ? (1u << 27) : 0u) |
		                       (cfg->has_layer_scalar ? (1u << 28) : 0u) |
		                       (cfg->moe_parallel_dense ? (1u << 29) : 0u) |
		                       (cfg->moe_router_rms_scale ? (1u << 30) : 0u);
		append_val(buf, flags);
		const uint32_t flags2 = (cfg->qk_norm_full_dim ? (1u << 0) : 0u) |
		                        (cfg->use_layer_norm ? (1u << 1) : 0u) |
		                        (cfg->qk_norm_per_head_layernorm ? (1u << 2) : 0u) |
		                        (cfg->parallel_attn_ffn ? (1u << 3) : 0u) |
		                        (cfg->single_sublayer_blocks ? (1u << 4) : 0u);
		append_val(buf, flags2);
		append_val(buf, cfg->logit_scale);
		append_val(buf, cfg->residual_scale);
		append_val(buf, cfg->ssm_norm_groups);
		append_val(buf, cfg->ssm_norm_eps);
		append_val(buf, cfg->ssm_dt_min);
		append_val(buf, cfg->ssm_dt_max);
		append_val(buf, cfg->shortconv_l_cache);
		append_val(buf, cfg->moe_latent_size);
		const uint8_t dfa = static_cast<uint8_t>(cfg->ffn_act);
		append_val(buf, dfa);
		append_val(buf, cfg->attn_temp_scale);
		append_val(buf, cfg->attn_temp_floor_scale);
		append_val(buf, cfg->attn_temp_pos_offset);
		const uint8_t mfa = static_cast<uint8_t>(cfg->moe_ffn_act);
		append_val(buf, mfa);
		append_val(buf, cfg->gemma4_ple_dim);
		append_val(buf, cfg->gemma4_ple_vocab_size);
		append_val(buf, cfg->altup_num_inputs);
		append_val(buf, cfg->altup_active_idx);
		const uint8_t acs_flag = cfg->altup_correct_scale ? 1u : 0u;
		append_val(buf, acs_flag);
		append_val(buf, cfg->laurel_rank);
		const uint32_t nsp =
			static_cast<uint32_t>(cfg->layer_activation_sparsity_std_mul.size());
		append_val(buf, nsp);
		if (!cfg->layer_activation_sparsity_std_mul.empty())
			append_pod(buf, cfg->layer_activation_sparsity_std_mul.data(),
			           cfg->layer_activation_sparsity_std_mul.size() * sizeof(float));
		append_val(buf, cfg->rope_scaling.partial_rotary_factor);
		const uint32_t nrff =
			static_cast<uint32_t>(cfg->rope_scaling.rope_freqs_factors.size());
		append_val(buf, nrff);
		if (!cfg->rope_scaling.rope_freqs_factors.empty())
			append_pod(buf, cfg->rope_scaling.rope_freqs_factors.data(),
			           cfg->rope_scaling.rope_freqs_factors.size() * sizeof(float));
		const uint32_t nlhd = static_cast<uint32_t>(cfg->layer_head_dims.size());
		append_val(buf, nlhd);
		if (!cfg->layer_head_dims.empty())
			append_pod(buf, cfg->layer_head_dims.data(),
			           cfg->layer_head_dims.size() * sizeof(uint32_t));
		const uint32_t nlkvh = static_cast<uint32_t>(cfg->layer_n_kv_heads.size());
		append_val(buf, nlkvh);
		if (!cfg->layer_n_kv_heads.empty())
			append_pod(buf, cfg->layer_n_kv_heads.data(),
			           cfg->layer_n_kv_heads.size() * sizeof(uint32_t));
		const uint32_t nldff = static_cast<uint32_t>(cfg->layer_d_ff.size());
		append_val(buf, nldff);
		if (!cfg->layer_d_ff.empty())
			append_pod(buf, cfg->layer_d_ff.data(),
			           cfg->layer_d_ff.size() * sizeof(uint32_t));
		const uint32_t nlkvs = static_cast<uint32_t>(cfg->layer_kv_source.size());
		append_val(buf, nlkvs);
		if (!cfg->layer_kv_source.empty())
			append_pod(buf, cfg->layer_kv_source.data(),
			           cfg->layer_kv_source.size() * sizeof(int32_t));
		const uint32_t nur = static_cast<uint32_t>(cfg->layer_use_rope.size());
		append_val(buf, nur);
		if (!cfg->layer_use_rope.empty())
			append_pod(buf, cfg->layer_use_rope.data(), cfg->layer_use_rope.size());
		const uint32_t nlm = static_cast<uint32_t>(cfg->layer_is_moe.size());
		append_val(buf, nlm);
		if (!cfg->layer_is_moe.empty())
			append_pod(buf, cfg->layer_is_moe.data(), cfg->layer_is_moe.size());
		append_val(buf, cfg->full_attention_interval);
		const uint32_t nlk = static_cast<uint32_t>(cfg->layer_kinds.size());
		append_val(buf, nlk);
		for (LayerKind lk : cfg->layer_kinds) {
			const uint8_t lkb = static_cast<uint8_t>(lk);
			append_val(buf, lkb);
		}
		/* SSM / DeltaNet */
		append_val(buf, cfg->ssm_conv_kernel);
		append_val(buf, cfg->ssm_key_heads);
		append_val(buf, cfg->ssm_val_heads);
		append_val(buf, cfg->ssm_key_dim);
		append_val(buf, cfg->ssm_val_dim);
		/* MoE */
		append_val(buf, cfg->n_experts);
		append_val(buf, cfg->n_experts_used);
		append_val(buf, cfg->d_ff_expert);
		append_val(buf, cfg->d_ff_shared);
		append_val(buf, cfg->expert_weights_scale);
		append_val(buf, cfg->first_k_dense_replace);
		append_val(buf, cfg->n_group);
		append_val(buf, cfg->topk_group);
		append_val(buf, cfg->routed_scaling_factor);
		append_val(buf, cfg->swiglu_limit);
		append_val(buf, cfg->swiglu_alpha);
		append_val(buf, cfg->swiglu_up_bias);
		/* mHC / QSA / PLE */
		append_val(buf, cfg->hc_mult);
		append_val(buf, cfg->hc_low_rank);
		const uint8_t mhc_v = static_cast<uint8_t>(cfg->mhc_variant);
		append_val(buf, mhc_v);
		append_val(buf, cfg->indexer_n_heads);
		append_val(buf, cfg->indexer_head_dim);
		append_val(buf, cfg->indexer_top_k);
		append_val(buf, cfg->indexer_kpool);
		const uint32_t ncr = static_cast<uint32_t>(cfg->compress_ratios.size());
		append_val(buf, ncr);
		if (!cfg->compress_ratios.empty())
			append_pod(buf, cfg->compress_ratios.data(), cfg->compress_ratios.size() * sizeof(uint32_t));
		append_val(buf, cfg->ple_ngram_size);
		append_val(buf, cfg->ple_heads_per_ngram);
		append_val(buf, cfg->ple_n_heads);
		append_val(buf, cfg->ple_head_dim);
		append_val(buf, cfg->ple_conv_kernel);
		append_val(buf, cfg->ple_eos_token_id);
		append_val(buf, cfg->ple_image_token_id);
		const uint32_t npl = static_cast<uint32_t>(cfg->ple_layers.size());
		append_val(buf, npl);
		if (!cfg->ple_layers.empty())
			append_pod(buf, cfg->ple_layers.data(), cfg->ple_layers.size() * sizeof(uint32_t));
		if (!cfg->ple_layer_multipliers.empty())
			append_pod(buf, cfg->ple_layer_multipliers.data(),
				   cfg->ple_layer_multipliers.size() * sizeof(uint64_t));
		if (!cfg->ple_head_offsets.empty())
			append_pod(buf, cfg->ple_head_offsets.data(), cfg->ple_head_offsets.size() * sizeof(uint32_t));
		if (!cfg->ple_head_vocab_sizes.empty())
			append_pod(buf, cfg->ple_head_vocab_sizes.data(),
				   cfg->ple_head_vocab_sizes.size() * sizeof(uint32_t));
		/* MLA + YaRN */
		append_val(buf, cfg->mla.q_lora_rank);
		append_val(buf, cfg->mla.kv_lora_rank);
		append_val(buf, cfg->mla.qk_nope_head_dim);
		append_val(buf, cfg->mla.qk_rope_head_dim);
		append_val(buf, cfg->mla.v_head_dim);
		append_val(buf, cfg->mla.attn_scale);
		append_val(buf, cfg->mla.rope_yarn_factor);
		append_val(buf, cfg->mla.rope_yarn_orig_ctx);
		append_val(buf, cfg->mla.rope_yarn_beta_fast);
		append_val(buf, cfg->mla.rope_yarn_beta_slow);
		append_val(buf, cfg->mla.rope_yarn_mscale);
		/* GLM-5 KDA / DSA */
		append_val(buf, cfg->glm5.kda.num_heads);
		append_val(buf, cfg->glm5.kda.head_dim);
		append_val(buf, cfg->glm5.kda.conv_kernel);
		append_val(buf, cfg->glm5.kda.gate_lower_bound);
		append_val(buf, cfg->glm5.dsa.n_heads);
		append_val(buf, cfg->glm5.dsa.head_dim);
		append_val(buf, cfg->glm5.dsa.kpool);
		append_val(buf, cfg->glm5.dsa.topk);
		append_val(buf, cfg->glm5.sinkhorn_iters);
		append_val(buf, cfg->glm5.hc_eps);
		/* Inkling 2 */
		append_val(buf, cfg->inkling2.vocab_padded);
		append_val(buf, cfg->inkling2.loop_start);
		append_val(buf, cfg->inkling2.loop_end);
		append_val(buf, cfg->inkling2.loop_passes);
		append_val(buf, cfg->inkling2.loop_gate_rank);
		append_val(buf, cfg->inkling2.attn_res_block);
		append_val(buf, cfg->inkling2.sliding_window);
		const uint32_t nswa = static_cast<uint32_t>(cfg->inkling2.swa_layers.size());
		append_val(buf, nswa);
		if (!cfg->inkling2.swa_layers.empty())
			append_pod(buf, cfg->inkling2.swa_layers.data(), cfg->inkling2.swa_layers.size());
		append_val(buf, cfg->inkling2.rel_dim);
		append_val(buf, cfg->inkling2.rel_extent);
		append_val(buf, cfg->inkling2.shortconv_kernel);
		append_val(buf, cfg->inkling2.log_scale_floor);
		append_val(buf, cfg->inkling2.log_scale_alpha);
		append_val(buf, cfg->inkling2.qk_clip);
		append_val(buf, cfg->inkling2.rel_clip);
		append_val(buf, cfg->inkling2.situ_beta);
		append_val(buf, cfg->inkling2.situ_linear_beta);
		append_val(buf, cfg->inkling2.final_logit_softcap);
		/* Generalized SWA + RoPE scaling */
		append_val(buf, cfg->sliding_window);
		const uint32_t nlsw = static_cast<uint32_t>(cfg->layer_sliding_windows.size());
		append_val(buf, nlsw);
		if (!cfg->layer_sliding_windows.empty())
			append_pod(buf, cfg->layer_sliding_windows.data(),
			           cfg->layer_sliding_windows.size() * sizeof(uint32_t));
		append_val(buf, cfg->rope_theta_local);
		const uint8_t rst = static_cast<uint8_t>(cfg->rope_scaling.type);
		append_val(buf, rst);
		append_val(buf, cfg->rope_scaling.factor);
		append_val(buf, cfg->rope_scaling.orig_ctx);
		append_val(buf, cfg->rope_scaling.low_freq_factor);
		append_val(buf, cfg->rope_scaling.high_freq_factor);
		append_val(buf, cfg->rope_scaling.beta_fast);
		append_val(buf, cfg->rope_scaling.beta_slow);
		append_val(buf, cfg->rope_scaling.mscale);
		append_val(buf, cfg->rope_scaling.mscale_all_dim);
		append_val(buf, cfg->rope_scaling.attention_factor);
		if (cfg->rope_scaling.type == RopeScalingType::LongRope) {
			append_val(buf, cfg->rope_scaling.longrope_max_pos);
			const uint32_t nsf =
				static_cast<uint32_t>(cfg->rope_scaling.short_factors.size());
			const uint32_t nlf =
				static_cast<uint32_t>(cfg->rope_scaling.long_factors.size());
			append_val(buf, nsf);
			if (!cfg->rope_scaling.short_factors.empty())
				append_pod(buf, cfg->rope_scaling.short_factors.data(),
				           cfg->rope_scaling.short_factors.size() * sizeof(float));
			append_val(buf, nlf);
			if (!cfg->rope_scaling.long_factors.empty())
				append_pod(buf, cfg->rope_scaling.long_factors.data(),
				           cfg->rope_scaling.long_factors.size() * sizeof(float));
		}
		/* Gemma / reusable forward-pass capabilities */
		append_val(buf, cfg->embed_scale);
		const uint8_t hpn = cfg->has_post_norms ? 1u : 0u;
		append_val(buf, hpn);
		const uint8_t ffa = static_cast<uint8_t>(cfg->ffn_act);
		append_val(buf, ffa);
		append_val(buf, cfg->attn_scale_override);
		append_val(buf, cfg->attn_logit_softcap);
		append_val(buf, cfg->final_logit_softcap);
	}
	if (tok) {
		append_val(buf, tok->vocab_size());
		append_val(buf, tok->bos_id());
		append_val(buf, tok->eos_id());
		const uint8_t tflags = (tok->is_gpt2_bpe() ? 1u : 0u) |
				       (tok->add_bos_default() ? 2u : 0u);
		append_val(buf, tflags);
		append_str(buf, tok->chat_template());
	}
	return sha256_bytes(buf.data(), buf.size());
}

Digest16 compute_prefix_namespace(const EngineOptions &opts, const ModelConfig &cfg,
                                  const ModelStore &store, const ModelStore *draft_store,
                                  const ModelConfig *draft_cfg, const Tokenizer &tok,
                                  const ComputeBackend *primary, const ComputeBackend *secondary,
                                  uint32_t resolved_split_layer, uint32_t resolved_hip_experts,
                                  bool has_recurrent_delta_s, bool &out_portable)
{
	const bool single_full =
		(opts.mode == ExecMode::SingleCpu ||
		 opts.mode == ExecMode::SingleMetal ||
		 opts.mode == ExecMode::SingleHip) &&
		primary && !secondary && !draft_store;
	const bool disagg_full =
		(opts.mode == ExecMode::PrefillDecode || opts.mode == ExecMode::PrefillAccel) &&
		secondary && !draft_store;
	const ComputeBackend *owner_be = disagg_full ? secondary : primary;
	/* --fast-prefill KV comes from lossy INT8-activation prefill: keep it out of the shared portable namespace. */
	out_portable = (single_full || disagg_full) && owner_be &&
	               owner_be->is_portable_pure_kv() && !opts.fast_prefill;
	const Digest32 model_fp = compute_store_fingerprint(store, &cfg, &tok);
	std::vector<uint8_t> buf;
	buf.reserve(256u);

	if (out_portable) {
		append_str(buf, "cpx1:portable");
		append_pod(buf, model_fp.data(), model_fp.size());
		const uint32_t kv_k = static_cast<uint32_t>(opts.kv_type_k);
		const uint32_t kv_v = static_cast<uint32_t>(opts.kv_type_v);
		append_val(buf, kv_k);
		append_val(buf, kv_v);
		if (cfg.rope_scaling.type == RopeScalingType::LongRope) {
			const uint8_t lr_long =
				rope_longrope_uses_long(cfg.rope_scaling, opts.context_len) ? 1u
											    : 0u;
			append_str(buf, "longrope");
			append_val(buf, lr_long);
		}
	} else {
		append_str(buf, "cpx1:strict");
		append_pod(buf, model_fp.data(), model_fp.size());
		if (draft_store) {
			const Digest32 draft_fp =
				compute_store_fingerprint(*draft_store, draft_cfg, nullptr);
			append_pod(buf, draft_fp.data(), draft_fp.size());
		}
		const uint32_t mode = static_cast<uint32_t>(opts.mode);
		const uint32_t pk   = primary ? static_cast<uint32_t>(primary->kind()) : 0xFFFFFFFFu;
		const uint32_t sk   = secondary ? static_cast<uint32_t>(secondary->kind()) : 0xFFFFFFFFu;
		const uint32_t kv_k = static_cast<uint32_t>(opts.kv_type_k);
		const uint32_t kv_v = static_cast<uint32_t>(opts.kv_type_v);
		const uint32_t dm   = static_cast<uint32_t>(opts.draft_mode);
		const uint8_t  wf32 = opts.wire_f32 ? 1u : 0u;
		append_val(buf, mode);
		append_val(buf, pk);
		append_val(buf, sk);
		append_val(buf, resolved_split_layer);
		append_val(buf, resolved_hip_experts);
		append_val(buf, kv_k);
		append_val(buf, kv_v);
		append_val(buf, dm);
		append_val(buf, wf32);
		if (opts.fast_prefill) /* appended only when set, so default namespaces keep their existing hashes */
			append_str(buf, "fast_prefill");
		if (cfg.rope_scaling.type == RopeScalingType::LongRope) {
			const uint8_t lr_long =
				rope_longrope_uses_long(cfg.rope_scaling, opts.context_len) ? 1u
											    : 0u;
			append_str(buf, "longrope");
			append_val(buf, lr_long);
		}
		if (draft_store && draft_cfg &&
		    draft_cfg->rope_scaling.type == RopeScalingType::LongRope) {
			const uint8_t dlr_long =
				rope_longrope_uses_long(draft_cfg->rope_scaling, opts.context_len)
					? 1u
					: 0u;
			append_str(buf, "draft_longrope");
			append_val(buf, dlr_long);
		}
		if (has_recurrent_delta_s) {
			if (opts.state_format != RecurrentStateFormat::Fp32)
				append_str(buf, std::string("live_state:") + recurrent_state_format_name(opts.state_format));
			const RecurrentStateFormat cached_sf = opts.resolved_cached_state_format();
			if (cached_sf != RecurrentStateFormat::Fp32)
				append_str(buf, std::string("state:") + recurrent_state_format_name(cached_sf));
		}
	}
	if (!opts.loras.empty()) {
		append_str(buf, "loras");
		for (const LoraSpec &sp : opts.loras) {
			append_str(buf, sp.name);
			append_str(buf, sp.path);
			uint32_t sb = 0u;
			std::memcpy(&sb, &sp.scale, sizeof(sb));
			append_val(buf, sb);
			const uint8_t da = sp.default_active ? 1u : 0u;
			append_val(buf, da);
		}
	}
	return sha256_prefix16(buf.data(), buf.size());
}

void munmap_backing_free(void *backing_ctx, void *cpu_ptr, size_t size)
{
	(void)backing_ctx;
	if (cpu_ptr && size > 0u)
		(void)munmap(cpu_ptr, size);
}

bool has_linear_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::LinearAttention)
			return true;
	}
	return false;
}

bool has_full_attention_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention)
			return true;
	}
	return false;
}

bool has_kda_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::KdaLinearAttention)
			return true;
	}
	return false;
}

bool has_dsa_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::DsaMla)
			return true;
	}
	return false;
}

/* Stored bytes of every tensor under each "blk.<n>." prefix, as the checkpoint ships them. */
std::vector<uint64_t> estimate_raw_layer_bytes(const ModelStore &store, const ModelConfig &cfg)
{
	const uint32_t n_layers = cfg.n_layers;
	std::vector<uint64_t> per_layer(n_layers, 0u);
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (name.size() <= 4u || name.compare(0u, 4u, "blk.") != 0)
			return;
		size_t dot = name.find('.', 4u);
		if (dot == std::string::npos || dot == 4u)
			return;
		uint64_t l = 0u;
		for (size_t i = 4u; i < dot; i++) {
			char c = name[i];
			if (c < '0' || c > '9')
				return;
			l = l * 10u + static_cast<uint64_t>(c - '0');
			if (l >= n_layers)
				return;
		}
		per_layer[static_cast<size_t>(l)] += tv.total_nbytes();
	});
	return per_layer;
}

/*
 * Raw layer bytes with dense MLA kv_b expansion substituted where it applies (`kv_b_elem_bytes`:
 * FP32 on R9700, FP16 on Metal).
 */
std::vector<uint64_t> estimate_layer_bytes(const ModelStore &store,
					   const ModelConfig &cfg,
					   size_t kv_b_elem_bytes = sizeof(float))
{
	const uint32_t n_layers = cfg.n_layers;
	std::vector<uint64_t> per_layer = estimate_raw_layer_bytes(store, cfg);

	if (cfg.uses_mla() && kv_b_elem_bytes > 0u) {
		/*
		 * Each MLA layer's kv_b is expanded into one dense [n_heads * (nope + v)][kv_lora_rank]
		 * matrix (FP32 on R9700, FP16 on Metal), replacing the stored kv_b or split k_b / v_b in
		 * the layer's footprint (KDA layers of Glm5Next have no kv_b).
		 */
		const MlaParams &mp = cfg.mla;
		const uint64_t dense = static_cast<uint64_t>(cfg.n_heads) *
				       (static_cast<uint64_t>(mp.qk_nope_head_dim) + mp.v_head_dim) *
				       mp.kv_lora_rank * kv_b_elem_bytes;
		for (uint32_t l = 0u; l < n_layers; l++) {
			if (!layer_kind_has_kv(cfg.layer_kind(l)))
				continue;
			const std::string pfx = "blk." + std::to_string(l) + ".";
			uint64_t stored = 0u;
			if (const TensorView *kvb = store.find_tensor(pfx + "attn_kv_b.weight")) {
				stored = kvb->total_nbytes();
			} else {
				const TensorView *kb = store.find_tensor(pfx + "attn_k_b.weight");
				const TensorView *vb = store.find_tensor(pfx + "attn_v_b.weight");
				if (!kb || !vb)
					continue;
				stored = kb->total_nbytes() + vb->total_nbytes();
			}
			per_layer[l] = per_layer[l] - std::min(per_layer[l], stored) + dense;
		}
	}
	return per_layer;
}

/* Routed-expert weight bytes of layers [layer_start, layer_end). */
uint64_t estimate_expert_bytes_in_layers(const ModelStore &store, uint32_t layer_start, uint32_t layer_end)
{
	static const char *const kExpSuffixes[] = {
		"ffn_gate_exps.weight",  "ffn_up_exps.weight",   "ffn_gate_up_exps.weight",
		"ffn_down_exps.weight",  "ffn_gate_exps.bias",   "ffn_up_exps.bias",
		"ffn_gate_up_exps.bias", "ffn_down_exps.bias",   "ffn_latent_down.weight",
		"ffn_latent_down.bias",  "ffn_latent_up.weight", "ffn_latent_up.bias",
	};
	uint64_t total = 0u;
	for (uint32_t l = layer_start; l < layer_end; l++) {
		const std::string pfx = "blk." + std::to_string(l) + ".";
		for (const char *suf : kExpSuffixes) {
			if (const TensorView *tv = store.find_tensor(pfx + suf))
				total += tv->total_nbytes();
		}
	}
	return total;
}

uint64_t estimate_total_expert_bytes(const ModelStore &store, uint32_t n_layers)
{
	return estimate_expert_bytes_in_layers(store, 0u, n_layers);
}

uint32_t effective_context_len(const ModelConfig &cfg, const EngineOptions &opts)
{
	if (opts.context_len == 0u)
		return cfg.max_seq_len > 0u ? cfg.max_seq_len : 2048u;
	if (cfg.max_seq_len > 0u && opts.context_len > cfg.max_seq_len)
		return cfg.max_seq_len;
	return opts.context_len;
}

uint64_t estimate_head_weight_bytes(const ModelStore &store, const ModelConfig &cfg, bool has_embed)
{
	uint64_t bytes = 0u;
	uint64_t emb_bytes = 0u;
	bool has_output = false;
	const bool want_mhc = cfg.has_mhc();

	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (name == "output.weight") {
			bytes += tv.total_nbytes();
			has_output = true;
		} else if (name == "token_embd.weight") {
			emb_bytes = tv.total_nbytes();
		} else if (name == "output_norm.weight" ||
		           (cfg.is_lfm2() && name == "token_embd_norm.weight") ||
		           (cfg.is_inkling2() && name == "output_res_query.weight")) {
			bytes += tv.total_nbytes();
		} else if (want_mhc && (name.compare(0u, 10u, "output_hc_") == 0 ||
		                        name.compare(0u, 8u, "hc_head_") == 0)) {
			bytes += tv.total_nbytes();
		}
	});
	if (!has_output && cfg.tied_embeddings && !has_embed)
		bytes += emb_bytes;
	return bytes;
}

uint32_t effective_batch_slots(const EngineOptions &opts)
{
	return std::clamp(opts.max_batch_size, 1u, kMaxBatchSlots);
}

/*
 * Elements of one cached K row: the compressed [c_kv | k_pe] latent of an MLA model (the row of its single
 * "KV head"), otherwise one KV head's head_dim.
 */
uint32_t kv_cache_row_elems(const ModelConfig &cfg)
{
	return cfg.uses_mla() ? static_cast<uint32_t>(mla_compressed_kv_row_elems(cfg.mla)) : cfg.head_dim;
}

/*
 * Bytes one cached token occupies in one attention layer's paged pool: the K and V rows of every KV head or,
 * for MLA, the single compressed latent row. An MLA pool has no V plane, so the V cache type never counts.
 */
uint64_t kv_pool_token_bytes_for_layer(const ModelConfig &cfg, uint32_t layer,
                                       const EngineOptions &opts)
{
	if (cfg.uses_mla())
		return kv_row_bytes(opts.kv_type_k, kv_cache_row_elems(cfg));
	if (!cfg.layer_owns_kv(layer))
		return 0u;
	const uint32_t nkvh = cfg.n_kv_heads_for_layer(layer);
	const uint32_t hd = cfg.head_dim_for_layer(layer);
	return static_cast<uint64_t>(nkvh) *
	       (kv_row_bytes(opts.kv_type_k, hd) + kv_row_bytes(opts.kv_type_v, hd));
}

uint64_t kv_pool_token_bytes(const ModelConfig &cfg, const EngineOptions &opts)
{
	if (cfg.uses_mla())
		return kv_row_bytes(opts.kv_type_k, kv_cache_row_elems(cfg));
	uint64_t worst = 0u;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (layer_kind_has_kv(cfg.layer_kind(l)) && cfg.layer_owns_kv(l) &&
		    !cfg.is_swa_layer(l))
			worst = std::max(worst, kv_pool_token_bytes_for_layer(cfg, l, opts));
	}
	if (worst > 0u)
		return worst;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (layer_kind_has_kv(cfg.layer_kind(l)) && cfg.layer_owns_kv(l))
			worst = std::max(worst, kv_pool_token_bytes_for_layer(cfg, l, opts));
	}
	if (worst > 0u)
		return worst;
	return static_cast<uint64_t>(cfg.n_kv_heads) * (kv_row_bytes(opts.kv_type_k, cfg.head_dim) +
	                                                kv_row_bytes(opts.kv_type_v, cfg.head_dim));
}

/* The requested K / V cache types can store the model's cached rows (MLA caches K only). */
bool kv_types_fit_model(const ModelConfig &cfg, const EngineOptions &opts)
{
	if (cfg.uses_mla())
		return kv_type_valid_for_head_dim(opts.kv_type_k, kv_cache_row_elems(cfg));
	if (!kv_type_valid_for_head_dim(opts.kv_type_k, cfg.head_dim) ||
	    !kv_type_valid_for_head_dim(opts.kv_type_v, cfg.head_dim))
		return false;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (!cfg.layer_owns_kv(l))
			continue;
		const uint32_t hd = cfg.head_dim_for_layer(l);
		if (!kv_type_valid_for_head_dim(opts.kv_type_k, hd) ||
		    !kv_type_valid_for_head_dim(opts.kv_type_v, hd))
			return false;
	}
	return true;
}

bool model_has_recurrent_delta_s(const ModelConfig &cfg)
{
	if (cfg.is_inkling2())
		return false;
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		const LayerKind k = cfg.layer_kind(l);
		if (k == LayerKind::LinearAttention || k == LayerKind::KdaLinearAttention ||
		    k == LayerKind::Mamba2)
			return true;
	}
	return false;
}

bool state_formats_fit_model(const ModelConfig &cfg, const EngineOptions &opts)
{
	const RecurrentStateFormat live_sf   = opts.state_format;
	const RecurrentStateFormat cached_sf = opts.resolved_cached_state_format();
	if (!recurrent_state_format_is_valid_live(live_sf) ||
	    !recurrent_state_format_is_valid_cached(cached_sf))
		return false;
	if (cfg.is_inkling2())
		return true;
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		const LayerKind k = cfg.layer_kind(l);
		size_t s_elems = 0u;
		if (k == LayerKind::KdaLinearAttention) {
			s_elems = cfg.glm5.kda.delta_state_elems();
		} else if (k == LayerKind::LinearAttention || k == LayerKind::Mamba2) {
			s_elems = static_cast<size_t>(cfg.ssm_val_heads) *
				  static_cast<size_t>(cfg.ssm_key_dim) *
				  static_cast<size_t>(cfg.ssm_val_dim);
		}
		if (s_elems > 0u &&
		    (!recurrent_state_valid_for_elems(live_sf, s_elems) ||
		     !recurrent_state_valid_for_elems(cached_sf, s_elems)))
			return false;
	}
	return true;
}

uint64_t estimate_layer_state_vram_bytes(const ModelConfig &cfg,
					 uint32_t layer,
					 uint32_t ctx_len,
					 uint32_t hist_slots,
					 uint32_t n_slots,
					 const EngineOptions &opts,
					 bool include_paged_kv = true)
{
	uint64_t bytes = 0u;
	const uint64_t seq   = static_cast<uint64_t>(ctx_len);
	const uint64_t slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(n_slots));

	if (cfg.is_inkling2()) {
		const Inkling2Params &ik = cfg.inkling2;
		const uint64_t visits = inkling2_layer_visits(ik, layer);
		const uint64_t conv_ch = 2ull * cfg.n_kv_heads * cfg.head_dim + 2ull * cfg.d_model;
		const uint64_t conv_hist = (ik.shortconv_kernel > 1u) ? (ik.shortconv_kernel - 1u) : 0ull;
		const uint64_t conv_bytes = conv_ch * conv_hist * sizeof(float);

		/*
		 * Full-attention visits share the paged K / V block pool (in the configured K / V types, left out
		 * when the caller sizes the pool from the remaining budget); sliding visits keep a private ring
		 * per slot.
		 */
		uint32_t pool_blocks = 0u;
		if (include_paged_kv) {
			pool_blocks = KvBlockPool::default_pool_blocks(static_cast<uint32_t>(slots), ctx_len,
								       opts.kv_pool_tokens);
			if (pool_blocks == 0u) {
				pool_blocks = static_cast<uint32_t>(std::min<uint64_t>(
					0xFFFFFFFFull,
					std::max<uint64_t>(1ull, slots * KvBlockPool::blocks_for_tokens(ctx_len))));
			}
		}
		return inkling2_layer_kv_bytes(cfg, layer, static_cast<uint32_t>(slots), ctx_len, pool_blocks,
					       opts.kv_type_k, opts.kv_type_v) +
		       slots * visits * conv_bytes;
	}

	const LayerKind kind = cfg.layer_kind(layer);
	if (layer_kind_has_kv(kind)) {
		if (cfg.layer_owns_kv(layer)) {
			/* Fixed bounded SWA ring is always resident; paged global KV pool is gated on include_paged_kv. */
			const uint64_t tok_b = kv_pool_token_bytes_for_layer(cfg, layer, opts);
			const uint32_t sw = cfg.layer_sliding_window(layer);
			if (sw > 0u) {
				const uint64_t rblks = KvBlockPool::swa_ring_blocks_for(
					sw, ctx_len,
					(opts.prefill_chunk > 0u) ? opts.prefill_chunk : 512u);
				bytes +=
					slots * rblks * static_cast<uint64_t>(kKvBlockSize) * tok_b;
			} else if (include_paged_kv) {
				uint64_t num_blocks = KvBlockPool::default_pool_blocks(
					static_cast<uint32_t>(slots), ctx_len, opts.kv_pool_tokens);
				if (num_blocks == 0u) {
					const uint64_t per_slot_blks =
						KvBlockPool::blocks_for_tokens(ctx_len);
					num_blocks =
						std::max<uint64_t>(1ull, slots * per_slot_blks);
				}
				bytes += num_blocks * static_cast<uint64_t>(kKvBlockSize) * tok_b;
			}
		}
		const uint32_t kpool = cfg.qsa_compress_ratio(layer);
		if (kpool > 0u && cfg.indexer_head_dim > 0u) {
			/* Per-slot QSA raw + pooled indexer keys (FP32) */
			uint64_t qsa_bytes = seq * cfg.indexer_head_dim * sizeof(float);
			const uint64_t max_blk = (seq / kpool) + 1ull;
			qsa_bytes += max_blk * cfg.indexer_head_dim * sizeof(float);
			bytes += slots * qsa_bytes;
		}
		if (kind == LayerKind::DsaMla && cfg.glm5.dsa.head_dim > 0u) {
			/* Per-slot DSA indexer [key | pool gate] rows + pooled block keys (FP32) */
			const DsaIndexerParams &dp = cfg.glm5.dsa;
			uint64_t dsa_bytes = seq * 2ull * dp.head_dim * sizeof(float);
			if (dp.kpool > 0u)
				dsa_bytes += ((seq / dp.kpool) + 2ull) * dp.head_dim * sizeof(float);
			bytes += slots * dsa_bytes;
		}
	} else if (kind == LayerKind::KdaLinearAttention) {
		/* KDA conv + delta-rule S state: live (n_slots x) + slot-0 snapshot (1x) + slot-0 history ring */
		const uint64_t conv_bytes = static_cast<uint64_t>(cfg.glm5.kda.conv_state_elems()) * sizeof(float);
		const uint64_t s_bytes    = static_cast<uint64_t>(
			recurrent_state_bytes(opts.state_format, cfg.glm5.kda.delta_state_elems()));
		bytes += (slots + 1ull + static_cast<uint64_t>(hist_slots)) * (conv_bytes + s_bytes);
	} else if (kind == LayerKind::ShortConv) {
		/* ShortConv rolling conv state only (no S matrix) */
		const uint64_t sc_hist = (cfg.shortconv_l_cache > 1u)
		                                 ? static_cast<uint64_t>(cfg.shortconv_l_cache - 1u)
		                                 : 0ull;
		const uint64_t conv_bytes =
			static_cast<uint64_t>(cfg.d_model) * sc_hist * sizeof(float);
		bytes += (slots + 1ull + static_cast<uint64_t>(hist_slots)) * conv_bytes;
	} else if (kind == LayerKind::LinearAttention || kind == LayerKind::Mamba2) {
		/* DeltaNet / Mamba-2 conv + S state: live (n_slots x) + slot-0 snapshot (1x) + slot-0 history ring */
		const uint64_t conv_hist = (cfg.ssm_conv_kernel > 1u)
					   ? static_cast<uint64_t>(cfg.ssm_conv_kernel - 1u)
					   : 0ull;
		const uint64_t conv_bytes = static_cast<uint64_t>(cfg.ssm_qkv_dim) *
					    conv_hist * sizeof(float);
		const size_t   s_elems    = static_cast<size_t>(cfg.ssm_val_heads) *
					    static_cast<size_t>(cfg.ssm_key_dim) *
					    static_cast<size_t>(cfg.ssm_val_dim);
		const uint64_t s_bytes    = static_cast<uint64_t>(recurrent_state_bytes(opts.state_format, s_elems));
		bytes += (slots + 1ull + static_cast<uint64_t>(hist_slots)) * (conv_bytes + s_bytes);
	}

	if (cfg.is_ple_layer(layer) && cfg.ple_conv_kernel > 1u) {
		/* PLE dilated conv state: live (n_slots x) + slot-0 snapshot (1x) + slot-0 history ring */
		const uint64_t dil = std::max<uint32_t>(1u, cfg.ple_ngram_size);
		const uint64_t hist_len = static_cast<uint64_t>(cfg.ple_conv_kernel - 1u) * dil;
		const uint64_t ple_bytes = static_cast<uint64_t>(cfg.residual_dim()) *
					   hist_len * sizeof(float);
		bytes += (slots + 1ull + static_cast<uint64_t>(hist_slots)) * ple_bytes;
	}

	return bytes;
}

/*
 * R9700 MLA attention scratch (FP32, engine/backend_hip.cpp): the projected query and per-head output rows of
 * one prefill chunk, the q_a / kv_a intermediates, the absorbed query and latent output of an absorbed
 * attention launch, kv_lora_rank-wide Split-K partials, and on the matrix-core paths the bounded per-head
 * k_nope | v working set of decompressed prefill.
 */
uint64_t estimate_mla_attention_scratch_bytes(const ModelConfig &cfg, const EngineOptions &opts, uint64_t cap)
{
	/* Tokens one absorbed launch covers: a decode batch, a short call, or one GLM-5.3 sparse DSA group. */
	constexpr uint64_t kAbsMaxItems     = std::max<uint64_t>(kMlaDecompressMinTokens - 1u, kMaxBatchSlots);
	constexpr uint64_t kGlm5SparseItems = 64ull;        /* HipBackend::kGlm5SparseItems */
	constexpr uint64_t kPrefillScratch  = 192ull << 20; /* HipBackend::kMlaPrefillScratchBytes */
	constexpr uint64_t kSplitKTargetWg  = 128ull;       /* HipBackend::kHipSplitKTargetWg */
	constexpr uint64_t kMaxSplitK       = 32ull;

	const MlaParams &mp   = cfg.mla;
	const uint64_t H      = cfg.n_heads;
	const uint64_t dq     = mp.qk_head_dim();
	const uint64_t dv     = mp.v_head_dim;
	const uint64_t kvl    = mp.kv_lora_rank;
	const uint64_t abs_it = cfg.is_glm5() ? std::max(kAbsMaxItems, kGlm5SparseItems) : kAbsMaxItems;
	/* Largest Split-K count a decode launch can pick: none once one item fills the grid. */
	const uint64_t splits = (H == 0u || H >= kSplitKTargetWg)
					? 1ull
					: std::clamp<uint64_t>((kSplitKTargetWg + H - 1ull) / H, 2ull, kMaxSplitK);

	uint64_t floats = cap * H * (dq + dv);                       /* q, per-head attention output */
	floats += cap * mp.kv_row_elems();                           /* raw kv_a projection */
	floats += 2ull * abs_it * H * kvl;                           /* absorbed queries, latent outputs */
	floats += abs_it * H * splits * (kvl + 2ull);                /* Split-K partials: row + (m, l) */
	if (mp.q_lora_rank > 0u)
		floats += 2ull * cap * mp.q_lora_rank;               /* q_a and its RMS-normed copy */
	uint64_t bytes = floats * sizeof(float);
	if (opts.matmul_path != MatmulPath::Scalar)
		bytes += kPrefillScratch + cap * H * 2ull * sizeof(float);
	return bytes;
}

} /* namespace */

uint64_t estimate_scratch_vram_bytes(const ModelConfig &cfg,
				     const EngineOptions &opts,
				     bool experts_only,
				     bool has_head,
				     uint32_t ctx_len)
{
	const uint64_t cap = std::max<uint64_t>(128ull, std::max<uint32_t>(1u, opts.prefill_chunk));
	const uint64_t d = cfg.d_model;
	const uint64_t res_d = cfg.residual_dim();
	uint64_t bytes = 2ull * cap * d * sizeof(float); /* x_norm + proj */

	if (cfg.is_moe()) {
		const uint64_t top_k = std::max<uint32_t>(1u, cfg.n_experts_used);
		bytes += cap * top_k * (sizeof(int32_t) + sizeof(float) +
					static_cast<uint64_t>(cfg.d_ff_expert) * sizeof(float));
		if (!experts_only) {
			bytes += cap * cfg.n_experts * sizeof(float);
			const uint64_t d_sh = (cfg.d_ff_shared > 0u) ? cfg.d_ff_shared : cfg.d_ff_expert;
			bytes += cap * (2ull * d_sh + d) * sizeof(float);
		}
		/* Nemotron-H latent MoE bottleneck: moe_lat_in_buf_ + moe_lat_acc_buf_ (the expert worker runs it too). */
		if (cfg.moe_latent_size > 0u)
			bytes += 2ull * cap * cfg.moe_latent_size * sizeof(float);

		if (cfg.swiglu_limit > 0.0f || cfg.moe_latent_size > 0u ||
		    cfg.moe_ffn_act == FfnActivation::ReLU2) {
			/* Clamped-SwiGLU, non-gated ReLU^2, and latent MoE experts take the per-expert
			 * path on every matmul_path (HipBackend::moe_limit_scratch_wanted); Metal non-gated
			 * ReLU^2 experts additionally allocate cap * top_k * (2 * d_ff_expert + 1) floats. */
			const uint64_t exp_in_d = std::max<uint64_t>(d, cfg.moe_latent_size);
			bytes += cap * (exp_in_d + 3ull * cfg.d_ff_expert) * sizeof(float);
			bytes += cap * top_k * (sizeof(uint32_t) + sizeof(float));
			if (cfg.moe_ffn_act == FfnActivation::ReLU2)
				bytes += cap * top_k * (2ull * cfg.d_ff_expert + 1ull) *
				         sizeof(float);
		} else if (opts.matmul_path != MatmulPath::Scalar) {
			/* Token-grouped MoE prefill scratch: sorted activations + index maps, the worst-case
			 * tile map, and per-expert counts/offsets (backends only group up to this many experts). */
			constexpr uint32_t kGroupedMoeMaxExperts = 512u;
			constexpr uint32_t kGroupedMoeTileRows   = 64u;
			const uint32_t n_local = std::min(cfg.n_experts, kGroupedMoeMaxExperts);
			const uint32_t cap32   = static_cast<uint32_t>(std::min<uint64_t>(cap, 0xFFFFFFFFull));
			bytes += cap * top_k * (4ull * d + 8ull);
			bytes += static_cast<uint64_t>(moe_max_group_tiles(cap32, static_cast<uint32_t>(top_k),
									   n_local, kGroupedMoeTileRows)) *
				 sizeof(MoeGroupTileDesc);
			bytes += (static_cast<uint64_t>(n_local) + 2ull) * sizeof(uint32_t);
		}
	}

	if (!experts_only) {
		/* token_ids, hidden, optional h_nextn */
		bytes += cap * (sizeof(int32_t) + 2ull * res_d * sizeof(float));

		if (cfg.has_any_mamba2() || cfg.has_any_shortconv()) {
			/* hy_proj_buf_ (in_proj rows) + hy_conv_buf_ (convolved xBC) + hy_y_buf_ (mixer output) */
			const bool m2 = cfg.has_any_mamba2();
			const bool sc = cfg.has_any_shortconv();
			const uint64_t in_w = std::max<uint64_t>(
				m2 ? static_cast<uint64_t>(cfg.ssm_inner_dim) + cfg.ssm_qkv_dim +
						cfg.ssm_val_heads
				   : 0ull,
				sc ? 3ull * d : 0ull);
			const uint64_t conv_w =
				std::max<uint64_t>(m2 ? cfg.ssm_qkv_dim : 0ull, sc ? d : 0ull);
			const uint64_t y_w =
				std::max<uint64_t>(m2 ? cfg.ssm_inner_dim : 0ull, sc ? d : 0ull);
			bytes += cap * (in_w + conv_w + y_w) * sizeof(float);
		}

		if (cfg.uses_mla()) {
			if (has_dsa_layers(cfg) || has_full_attention_layers(cfg) || cfg.has_mtp())
				bytes += estimate_mla_attention_scratch_bytes(cfg, opts, cap);
		} else {
			const uint64_t q_dim = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
			const uint64_t kv_dim = static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;
			bytes += cap * (4ull * q_dim + 2ull * kv_dim) * sizeof(float);

			if (has_full_attention_layers(cfg)) {
				/* Split-K FlashDecoding scratch (splitk_o_buf_ + splitk_ml_buf_) */
				const uint64_t n_slots = static_cast<uint64_t>(effective_batch_slots(opts));
				constexpr uint64_t kMaxGqaSplitK = 64ull;
				bytes += n_slots * static_cast<uint64_t>(cfg.n_heads) * kMaxGqaSplitK *
					 (static_cast<uint64_t>(cfg.head_dim) + 2ull) * sizeof(float);
			}
		}

		if (has_linear_layers(cfg)) {
			bytes += cap * (2ull * cfg.ssm_qkv_dim + 2ull * cfg.ssm_inner_dim +
					2ull * cfg.ssm_val_heads) * sizeof(float);
			/* Shared Chunked WY DeltaNet prefill scratch (dn_q_norm/k_norm/w/u/g_cum/y_raw). */
			if (opts.matmul_path != MatmulPath::Scalar && cfg.ssm_val_heads > 0u &&
			    deltanet_chunk_dims_eligible(cfg.ssm_key_dim, cfg.ssm_val_dim)) {
				const uint32_t cap32 = static_cast<uint32_t>(std::min<uint64_t>(cap, 0xFFFFFFFFull));
				bytes += deltanet_chunk_scratch_bytes(cap32, cfg.ssm_val_heads,
								      cfg.ssm_key_dim, cfg.ssm_val_dim);
			}
		}
		if (has_kda_layers(cfg)) {
			constexpr uint64_t kKdaSubBatch = 512ull; /* HipBackend::kKdaSubBatch */
			const KdaParams &kp = cfg.glm5.kda;
			const uint64_t W    = kp.width();
			const uint64_t H    = kp.num_heads;
			const uint64_t hd   = kp.head_dim;
			const uint64_t rows = (std::min<uint64_t>(cap, kKdaSubBatch) / kKdaChunkSize) * kKdaChunkSize;
			const uint64_t chunks = rows / kKdaChunkSize;
			const uint64_t kda_floats = 9ull * rows * W + rows * (H + hd) +
						    4ull * H * rows * hd + H * rows * kKdaChunkSize +
						    H * chunks * hd;
			bytes += kda_floats * sizeof(float);
		}
		if (has_dsa_layers(cfg) && cfg.glm5.dsa.head_dim > 0u && cfg.glm5.dsa.kpool > 0u) {
			constexpr uint64_t kGlm5SparseItems = 64ull; /* HipBackend::kGlm5SparseItems */
			const DsaIndexerParams &dp = cfg.glm5.dsa;
			const uint64_t id      = dp.head_dim;
			const uint64_t ih      = dp.n_heads;
			const uint64_t keep    = std::max<uint64_t>(1ull, dp.topk / dp.kpool);
			const uint64_t max_blk = std::max<uint64_t>(16ull, static_cast<uint64_t>(ctx_len) / dp.kpool + 2ull);
			bytes += (cap * (2ull * id + ih) + kGlm5SparseItems * (ih * id + max_blk)) * sizeof(float);
			bytes += kGlm5SparseItems * (keep + 1ull) * sizeof(uint32_t);
		}
		/* Dense FFN scratch: dense models plus any dense layers of an MoE model (leading, interleaved, or parallel). */
		if (cfg.has_any_dense_ffn_layer() && cfg.max_d_ff() > 0u)
			bytes += 2ull * cap * cfg.max_d_ff() * sizeof(float);
		if (cfg.has_mhc()) {
			if (cfg.is_glm5()) {
				const uint64_t hc = cfg.hc_mult;
				const uint64_t rows = (2ull + hc) * hc;
				bytes += cap * (static_cast<uint64_t>(glm5_mhc_inject_width(cfg.hc_mult)) +
						rows + 1ull) * sizeof(float);
			} else {
				const uint64_t lr = std::max<uint32_t>(1u, cfg.hc_low_rank);
				bytes += cap * (res_d + 2ull * lr + 3ull * cfg.hc_mult) * sizeof(float);
			}
		}
		if (cfg.indexer_n_heads > 0u && cfg.indexer_head_dim > 0u && cfg.indexer_kpool > 0u) {
			const uint64_t max_blk = static_cast<uint64_t>(ctx_len) / cfg.indexer_kpool + 2ull;
			const uint64_t sel_blk = std::max<uint64_t>(1ull, cfg.indexer_top_k / cfg.indexer_kpool);
			bytes += cap * (static_cast<uint64_t>(cfg.indexer_n_heads) * cfg.indexer_head_dim +
					cfg.indexer_head_dim + max_blk) * sizeof(float);
			bytes += cap * (sel_blk + 1ull) * sizeof(uint32_t);
		}
		if (cfg.has_ple()) {
			const uint64_t emb_dim = static_cast<uint64_t>(cfg.ple_n_heads) * cfg.ple_head_dim;
			const uint64_t n_ple = std::max<size_t>(1u, cfg.ple_layers.size());
			bytes += n_ple * cap * emb_dim * sizeof(float);
			bytes += cap * 4ull * res_d * sizeof(float);
		}
		if (cfg.has_gemma4_ple()) {
			/* Upper bound of Metal gemma4_ple_{inp,cur,gate}_buf_ and HIP gemma4_ple_{,gate_}buf_. */
			bytes += cap *
			         (d + (std::max<uint64_t>(1ull, cfg.n_layers) + 1ull) *
			                      cfg.gemma4_ple_dim) *
			         sizeof(float);
		}
		if (cfg.has_altup()) {
			/* Upper bound of Metal altup_* + laurel_* and HIP g3n_* buffers. */
			bytes += cap *
			         (res_d + 4ull * d + cfg.altup_num_inputs +
			          std::max<uint64_t>(1ull, cfg.laurel_rank)) *
			         sizeof(float);
		}
		if (has_head) {
			const uint64_t logit_rows = std::max<uint64_t>(
				{1ull,
				 static_cast<uint64_t>(spec_max_verify_rows(opts)),
				 static_cast<uint64_t>(effective_batch_slots(opts))});
			bytes += logit_rows * cfg.vocab_size * sizeof(float);
		}
	}

	return bytes;
}

namespace
{

/* Two-stage scaling: 0.875 * GiB gives 28.0 for 32 GiB; resolve_hip_budget_bytes then applies its 0.90 * 1e9
 * usable share, preserving the exact legacy 32 GiB split. */
/* Share of the reported HIP VRAM an auto budget claims, and the budget used when the runtime reports none. */
constexpr double kHipAutoBudgetShare   = 0.875;
constexpr float  kHipFallbackBudgetGb  = 28.0f;
constexpr float  kCudaFallbackBudgetGb = 21.0f;

/* HIP VRAM reported by `b` when `choice` selects HIP; 0 otherwise or when the runtime cannot say. */
uint64_t hip_total_vram_bytes(GpuChoice choice, const ComputeBackend *b)
{
	return (choice == GpuChoice::Hip && b) ? b->total_vram_bytes() : 0u;
}

/* Discrete GPU VRAM reported by `b` when `choice` selects HIP or CUDA; 0 otherwise. */
uint64_t discrete_total_vram_bytes(GpuChoice choice, const ComputeBackend *b)
{
	return ((choice == GpuChoice::Hip || choice == GpuChoice::Cuda) && b)
		       ? b->total_vram_bytes()
		       : 0u;
}

/*
 * Resolves an auto (0) hip_vram_budget_gb in place from the HIP backend's reported VRAM. Must run once the
 * HIP backend exists and before any split / expert / KV pool sizing reads the budget.
 */
void resolve_auto_hip_budget(EngineOptions &opts, uint64_t hip_total_bytes)
{
	opts.hip_vram_budget_gb = resolve_auto_hip_budget_gb(opts.hip_vram_budget_gb, hip_total_bytes);
}

double resolve_discrete_budget_bytes(const EngineOptions &opts, bool is_cuda)
{
	const float budget_gb =
		is_cuda
			? ((std::isfinite(opts.cuda_vram_budget_gb) && opts.cuda_vram_budget_gb > 0.0f)
				   ? opts.cuda_vram_budget_gb
				   : kCudaFallbackBudgetGb)
			: ((std::isfinite(opts.hip_vram_budget_gb) && opts.hip_vram_budget_gb > 0.0f)
				   ? opts.hip_vram_budget_gb
				   : kHipFallbackBudgetGb);
	return static_cast<double>(std::max(1.0f, budget_gb)) * 1e9 * 0.90;
}

double resolve_hip_budget_bytes(const EngineOptions &opts)
{
	return resolve_discrete_budget_bytes(opts, false);
}

/* Layers of [layer_start, layer_end) whose K / V live in the paged pool (Inkling 2: every full-attention visit). */
uint64_t count_paged_kv_layers(const ModelConfig &cfg, uint32_t layer_start, uint32_t layer_end)
{
	uint64_t n = 0u;
	for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
		if (cfg.is_inkling2()) {
			/* Every visit of a table-addressed layer holds a K / V array over the pool's blocks. */
			if (!inkling2_layer_uses_ring(cfg.inkling2, l))
				n += inkling2_layer_visits(cfg.inkling2, l);
		} else if (layer_kind_has_kv(cfg.layer_kind(l)) && cfg.layer_owns_kv(l) &&
		           !cfg.is_swa_layer(l)) {
			n++;
		}
	}
	return n;
}

/*
 * Device bytes a HIP backend keeps resident for layers [layer_start, layer_end) besides token scratch and
 * the paged KV pool: weights (less the experts offloaded to the other device), per-layer recurrent / index
 * state, and the embedding / head it owns.
 */
bool moe_cache_config_supported(const ModelConfig &cfg)
{
	return cfg.is_moe() && cfg.n_experts > 1u && !cfg.is_bidirectional() &&
	       !cfg.is_inkling2() && !cfg.has_mhc() && !cfg.is_glm5() &&
	       !(cfg.uses_mla() && cfg.swiglu_limit > 0.0f) &&
	       !ffn_activation_is_non_gated(cfg.moe_ffn_act) && cfg.moe_latent_size == 0u;
}

uint32_t resolve_moe_cache_slots_for_slice(const ModelStore &store, const ModelConfig &cfg,
                                           const EngineOptions &opts, uint32_t layer_start,
                                           uint32_t layer_end, uint32_t n_local_experts)
{
	if (!moe_cache_config_supported(cfg) || n_local_experts <= 1u)
		return 0u;
	if (opts.moe_cache_slots > 0u)
		return (opts.moe_cache_slots < n_local_experts) ? opts.moe_cache_slots : 0u;
	if (std::isfinite(opts.moe_cache_gb) && opts.moe_cache_gb > 0.0f) {
		const uint64_t total_exp_b =
			estimate_expert_bytes_in_layers(store, layer_start, layer_end);
		const uint64_t per_slot =
			(total_exp_b + static_cast<uint64_t>(cfg.n_experts) - 1ull) /
			static_cast<uint64_t>(cfg.n_experts);
		if (per_slot == 0u)
			return 0u;
		const double raw_budget = static_cast<double>(opts.moe_cache_gb) * 1e9;
		const uint64_t budget_b =
			(raw_budget >= 0x1p64)
				? std::numeric_limits<uint64_t>::max()
				: std::max<uint64_t>(1u, static_cast<uint64_t>(raw_budget));
		const uint64_t s = std::clamp<uint64_t>(budget_b / per_slot, 1ull, n_local_experts);
		return (s < n_local_experts) ? static_cast<uint32_t>(s) : 0u;
	}
	return 0u;
}

ExpertSlice make_moe_cache_slice(uint32_t exp_start, uint32_t exp_end, bool experts_only,
                                 bool load_mtp, uint32_t cache_slots, MoeColdTier cold_tier)
{
	ExpertSlice s{};
	s.exp_start = exp_start;
	s.exp_end = exp_end;
	s.experts_only = experts_only;
	s.load_mtp = load_mtp;
	s.cache_slots = cache_slots;
	s.cold_tier = cold_tier;
	return s;
}

uint64_t estimate_hip_resident_bytes(const ModelStore &store, const ModelConfig &cfg,
                                     const EngineOptions &opts, uint32_t ctx_len,
                                     uint32_t effective_slots, uint32_t hist_slots,
                                     uint32_t layer_start, uint32_t layer_end, bool has_embed,
                                     bool has_head, uint32_t offloaded_experts,
                                     uint32_t moe_cache_slots = 0u)
{
	const std::vector<uint64_t> per_layer_w = estimate_layer_bytes(store, cfg);
	uint64_t bytes = 0u;
	if (has_embed) {
		if (const TensorView *emb = store.find_tensor("token_embd.weight"))
			bytes += emb->total_nbytes();
	}
	if (has_head)
		bytes += estimate_head_weight_bytes(store, cfg, has_embed);

	uint64_t owned_layer_w = 0u;
	for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
		owned_layer_w += per_layer_w[l];
		bytes += estimate_layer_state_vram_bytes(cfg, l, ctx_len, hist_slots, effective_slots, opts,
							 /*include_paged_kv=*/false);
	}
	const uint32_t n_local =
		(cfg.n_experts > offloaded_experts) ? (cfg.n_experts - offloaded_experts) : 0u;
	const uint32_t uncached_experts = (moe_cache_slots > 0u && moe_cache_slots < n_local)
	                                          ? (n_local - moe_cache_slots)
	                                          : 0u;
	const uint32_t unresident_experts = offloaded_experts + uncached_experts;
	if (unresident_experts > 0u && cfg.n_experts > 0u) {
		const uint64_t range_exp_b =
			estimate_expert_bytes_in_layers(store, layer_start, layer_end);
		const uint64_t off_b = (range_exp_b * unresident_experts) / cfg.n_experts;
		owned_layer_w = (owned_layer_w > off_b) ? owned_layer_w - off_b : 0u;
	}
	return bytes + owned_layer_w;
}

void resolve_kv_pool_initial_and_max_tokens(uint32_t max_tokens, uint32_t context_len,
                                            bool grow_enabled, bool explicit_pool_tokens,
                                            uint32_t &out_init_tokens, uint32_t &out_max_tokens)
{
	if (!grow_enabled || explicit_pool_tokens || max_tokens == 0u) {
		out_init_tokens = max_tokens;
		out_max_tokens = 0u;
		return;
	}
	const uint32_t floor_tokens = std::min(context_len, 4096u);
	const uint32_t quarter_tokens = max_tokens / 4u;
	uint32_t init_raw = std::min(max_tokens, std::max(floor_tokens, quarter_tokens));
	const uint32_t gran = (max_tokens >= 2048u) ? (64u * kKvBlockSize) : kKvBlockSize;
	init_raw = ((init_raw + gran - 1u) / gran) * gran;
	if (init_raw >= max_tokens) {
		out_init_tokens = max_tokens;
		out_max_tokens = 0u;
		return;
	}
	out_init_tokens = std::max(kKvBlockSize, init_raw);
	out_max_tokens = max_tokens;
}

KvPoolConfig build_paged_kv_config(const EngineOptions &opts, const ModelConfig &cfg,
                                   uint32_t context_len, uint32_t slots, uint32_t max_pool_tokens,
                                   uint32_t pchunk, bool allow_grow)
{
	uint32_t init_toks = max_pool_tokens;
	uint32_t max_toks = 0u;
	resolve_kv_pool_initial_and_max_tokens(
		max_pool_tokens, context_len, allow_grow && opts.kv_pool_grow && !cfg.is_inkling2(),
		opts.kv_pool_tokens > 0u, init_toks, max_toks);
	KvPoolConfig out{};
	out.max_seq_len = context_len;
	out.max_slots = slots;
	out.kv_pool_tokens = init_toks;
	out.kv_type_k = opts.kv_type_k;
	out.kv_type_v = opts.kv_type_v;
	out.live_state_format = opts.state_format;
	out.cached_state_format = opts.resolved_cached_state_format();
	out.prefill_chunk = pchunk;
	out.kv_pool_max_tokens = max_toks;
	return out;
}

uint32_t resolve_auto_kv_pool_tokens(const ModelStore &store, const ModelConfig &cfg,
                                     const EngineOptions &opts, uint32_t ctx_len,
                                     uint32_t effective_slots, bool hip_owns_layers,
                                     uint32_t hip_layer_start, uint32_t hip_layer_end,
                                     bool hip_has_embed, bool hip_has_head,
                                     uint32_t hip_offloaded_experts = 0u,
                                     uint64_t extra_fixed_bytes = 0u, uint32_t moe_cache_slots = 0u)
{
	if (opts.kv_pool_tokens > 0u)
		return opts.kv_pool_tokens;

	const uint64_t slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(effective_slots));
	uint64_t desired = slots * static_cast<uint64_t>(ctx_len);

	if (hip_owns_layers && hip_layer_end > hip_layer_start && effective_slots > 1u) {
		const uint64_t n_hip_full = count_paged_kv_layers(cfg, hip_layer_start, hip_layer_end);
		if (n_hip_full > 0u) {
			const uint32_t hist_slots = (opts.mode == ExecMode::Speculative)
						    ? spec_max_verify_rows(opts) : 0u;
			const uint64_t fixed_bytes =
				extra_fixed_bytes +
				estimate_scratch_vram_bytes(cfg, opts, /*experts_only=*/false,
			                                    hip_has_head, ctx_len) +
				estimate_hip_resident_bytes(
					store, cfg, opts, ctx_len, effective_slots, hist_slots,
					hip_layer_start, hip_layer_end, hip_has_embed, hip_has_head,
					hip_offloaded_experts, moe_cache_slots);
			const uint64_t per_block_bytes = n_hip_full * static_cast<uint64_t>(kKvBlockSize) *
							 kv_pool_token_bytes(cfg, opts);
			const double budget_bytes = resolve_discrete_budget_bytes(
				opts, opts.mode == ExecMode::SingleCuda ||
					      (opts.mode == ExecMode::Speculative &&
					       opts.target_gpu == GpuChoice::Cuda));
			const uint64_t floor_tokens = std::max<uint64_t>(
				static_cast<uint64_t>(ctx_len), slots * 256ull);
			if (per_block_bytes > 0u) {
				uint64_t max_toks = 0u;
				if (budget_bytes > static_cast<double>(fixed_bytes)) {
					const uint64_t max_blks = static_cast<uint64_t>(
						(budget_bytes - static_cast<double>(fixed_bytes)) /
						static_cast<double>(per_block_bytes));
					max_toks = max_blks * static_cast<uint64_t>(kKvBlockSize);
				}
				desired = std::min<uint64_t>(desired, std::max<uint64_t>(floor_tokens, max_toks));
			}
		}
	}

	return static_cast<uint32_t>(std::min<uint64_t>(desired, 0xFFFFFFFFULL));
}

/* The slice of a model one backend owns, for sizing its Metal working set before any weight upload. */
struct MetalSideSpec {
	const ModelStore *store          = nullptr;
	const ModelConfig *cfg           = nullptr;
	uint32_t          layer_start    = 0u;
	uint32_t          layer_end      = 0u;
	bool              has_embed      = false;
	bool              has_head       = false;
	uint32_t          exp_start      = 0u; /* owned routed experts [exp_start, exp_end) of every owned layer */
	uint32_t          exp_end        = 0u; /* 0 with exp_start == 0: all experts */
	uint32_t moe_cache_slots = 0u;         /* 0 = all local experts resident */
	bool              experts_only   = false;
	uint32_t          n_slots        = 1u;
	uint32_t          hist_slots     = 0u;
	uint32_t          kv_pool_tokens = 0u;
};

/* Weights + per-layer state (including the paged KV pool) + scratch the described slice keeps resident. */
uint64_t estimate_metal_side_bytes(const EngineOptions &opts, const MetalSideSpec &spec)
{
	const ModelConfig &cfg = *spec.cfg;
	const ModelStore &store = *spec.store;
	const uint32_t ctx_len = effective_context_len(cfg, opts);
	const uint32_t layer_end = std::min(spec.layer_end, cfg.n_layers);

	double owned_experts = 1.0;
	if (cfg.n_experts > 0u) {
		uint32_t n_local = cfg.n_experts;
		if (!(spec.exp_start == 0u && spec.exp_end == 0u)) {
			const uint32_t end = std::min(spec.exp_end, cfg.n_experts);
			n_local = (end > spec.exp_start) ? (end - spec.exp_start) : 0u;
		}
		const uint32_t resident =
			(spec.moe_cache_slots > 0u && spec.moe_cache_slots < n_local)
				? spec.moe_cache_slots
				: n_local;
		owned_experts = static_cast<double>(resident) / static_cast<double>(cfg.n_experts);
	}

	EngineOptions sized = opts;
	sized.kv_pool_tokens = spec.kv_pool_tokens;

	const std::vector<uint64_t> per_layer_w = estimate_layer_bytes(store, cfg, sizeof(uint16_t));
	uint64_t bytes = 0u;
	for (uint32_t l = spec.layer_start; l < layer_end; l++) {
		const uint64_t exp_b = std::min(per_layer_w[l], estimate_expert_bytes_in_layers(store, l, l + 1u));
		bytes += static_cast<uint64_t>(static_cast<double>(exp_b) * owned_experts);
		if (spec.experts_only)
			continue;
		bytes += per_layer_w[l] - exp_b;
		bytes += estimate_layer_state_vram_bytes(cfg, l, ctx_len, spec.hist_slots, spec.n_slots, sized);
	}
	if (!spec.experts_only) {
		if (spec.has_embed) {
			if (const TensorView *emb = store.find_tensor("token_embd.weight"))
				bytes += emb->total_nbytes();
		}
		if (spec.has_head)
			bytes += estimate_head_weight_bytes(store, cfg, spec.has_embed);
	}
	bytes += estimate_scratch_vram_bytes(cfg, opts, spec.experts_only, spec.has_head && !spec.experts_only,
					     ctx_len);
	return bytes;
}

/*
 * Metal footprint of the MTP block: its weights and the contiguous 1-slot FP16 MTP KV cache. A standalone draft backend
 * (separate MTP model, or draft_gpu != target_gpu) also holds its own embedding, head and scratch; with standalone ==
 * false the block loads next to the trunk on the target backend, whose estimate already counts those shared parts.
 */
uint64_t estimate_mtp_metal_side_bytes(const ModelStore &store,
				       const ModelConfig &cfg,
				       const EngineOptions &opts,
				       bool standalone)
{
	const uint32_t ctx_len = effective_context_len(cfg, opts);
	uint32_t mtp_l = cfg.mtp_layer_idx();
	if (!store.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
	    store.find_tensor("blk.0.nextn.eh_proj.weight")) {
		mtp_l = 0u;
	}
	const std::string blk_pfx       = "blk." + std::to_string(mtp_l) + ".";
	const std::string blk_nextn_pfx = blk_pfx + "nextn.";
	const bool blk_has_attn = store.find_tensor(blk_pfx + "attn_q.weight") != nullptr ||
				  store.find_tensor(blk_pfx + "attn_kv_a_mqa.weight") != nullptr;

	uint64_t bytes = 0u;
	if (standalone) {
		if (const TensorView *emb = store.find_tensor("token_embd.weight"))
			bytes += emb->total_nbytes();
		bytes += estimate_head_weight_bytes(store, cfg, /*has_embed=*/true);
	}

	uint64_t mtp_w = 0u;
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if ((blk_has_attn && name.compare(0u, blk_pfx.size(), blk_pfx) == 0) ||
		    (!blk_has_attn && name.compare(0u, blk_nextn_pfx.size(), blk_nextn_pfx) == 0) ||
		    name.compare(0u, 6u, "nextn.") == 0 ||
		    name.compare(0u, 4u, "mtp.") == 0) {
			mtp_w += tv.total_nbytes();
		}
	});
	if (cfg.uses_mla()) {
		const std::string layer_pfx = blk_has_attn ? blk_pfx : std::string("nextn.");
		uint64_t stored = 0u;
		bool has_kvb = false;
		if (const TensorView *kvb = store.find_tensor(layer_pfx + "attn_kv_b.weight")) {
			stored = kvb->total_nbytes();
			has_kvb = true;
		} else {
			const TensorView *kb = store.find_tensor(layer_pfx + "attn_k_b.weight");
			const TensorView *vb = store.find_tensor(layer_pfx + "attn_v_b.weight");
			if (kb && vb) {
				stored = kb->total_nbytes() + vb->total_nbytes();
				has_kvb = true;
			}
		}
		if (has_kvb) {
			const MlaParams &mp = cfg.mla;
			const uint64_t dense = static_cast<uint64_t>(cfg.n_heads) *
					       (static_cast<uint64_t>(mp.qk_nope_head_dim) + mp.v_head_dim) *
					       mp.kv_lora_rank * sizeof(uint16_t);
			mtp_w = mtp_w - std::min(mtp_w, stored) + dense;
		}
	}
	bytes += mtp_w;

	/* Contiguous 1-slot FP16 MTP KV cache (+ DSA indexer state for GLM-5.3). */
	const uint64_t seq = static_cast<uint64_t>(ctx_len);
	if (cfg.uses_mla()) {
		bytes += seq * static_cast<uint64_t>(mla_compressed_kv_row_elems(cfg.mla)) * sizeof(uint16_t);
	} else {
		bytes += 2ull * seq * static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim * sizeof(uint16_t);
	}
	if (cfg.is_glm5() && cfg.glm5.dsa.head_dim > 0u) {
		const DsaIndexerParams &dp = cfg.glm5.dsa;
		bytes += seq * 2ull * dp.head_dim * sizeof(float);
		if (dp.kpool > 0u)
			bytes += ((seq / dp.kpool) + 2ull) * dp.head_dim * sizeof(float);
	}

	if (standalone)
		bytes += estimate_scratch_vram_bytes(cfg, opts, /*experts_only=*/false, /*has_head=*/true, ctx_len);
	return bytes;
}

/* A side that owns the whole model: every layer, the embedding, the head and all experts. */
MetalSideSpec full_model_side(const ModelStore &store, const ModelConfig &cfg, uint32_t n_slots,
                              uint32_t hist_slots, uint32_t kv_pool_tokens,
                              uint32_t moe_cache_slots = 0u)
{
	MetalSideSpec spec;
	spec.store = &store;
	spec.cfg = &cfg;
	spec.layer_end = cfg.n_layers;
	spec.has_embed = true;
	spec.has_head = true;
	spec.moe_cache_slots = moe_cache_slots;
	spec.n_slots = n_slots;
	spec.hist_slots = hist_slots;
	spec.kv_pool_tokens = kv_pool_tokens;
	return spec;
}

/* Budget in bytes `b` must keep its Metal footprint under; 0 when `choice` is not Metal or nothing bounds it. */
uint64_t metal_budget_bytes_for(const EngineOptions &opts, GpuChoice choice, const ComputeBackend *b)
{
	if (choice != GpuChoice::Metal || !b)
		return 0u;
	return resolve_metal_budget_bytes(opts.metal_vram_budget_gb, b->recommended_working_set_bytes());
}

/* Smallest non-zero limit of `a` and `b`; 0 when neither is bounded. */
uint64_t tighter_limit(uint64_t a, uint64_t b)
{
	return (a == 0u) ? b : (b == 0u) ? a : std::min(a, b);
}

/*
 * Caps `pool_tokens` so the largest single K or V plane of a layer's paged pool stays within
 * `max_buffer_bytes` (Metal maxBufferLength); 0 leaves the pool unchanged.
 */
uint32_t clamp_kv_pool_to_buffer_limit(const ModelConfig &cfg,
				       const EngineOptions &opts,
				       uint32_t pool_tokens,
				       uint64_t max_buffer_bytes)
{
	if (max_buffer_bytes == 0u)
		return pool_tokens;
	uint64_t k_bytes =
		cfg.uses_mla() ? kv_row_bytes(opts.kv_type_k, kv_cache_row_elems(cfg)) : 0u;
	uint64_t v_bytes = 0u;
	if (!cfg.uses_mla()) {
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			if (!layer_kind_has_kv(cfg.layer_kind(l)) || !cfg.layer_owns_kv(l) ||
			    cfg.is_swa_layer(l))
				continue;
			const uint64_t nkvh = cfg.n_kv_heads_for_layer(l);
			const uint32_t hd = cfg.head_dim_for_layer(l);
			k_bytes = std::max(k_bytes, nkvh * kv_row_bytes(opts.kv_type_k, hd));
			v_bytes = std::max(v_bytes, nkvh * kv_row_bytes(opts.kv_type_v, hd));
		}
		if (k_bytes == 0u && v_bytes == 0u) {
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				if (!layer_kind_has_kv(cfg.layer_kind(l)) || !cfg.layer_owns_kv(l))
					continue;
				const uint64_t nkvh = cfg.n_kv_heads_for_layer(l);
				const uint32_t hd = cfg.head_dim_for_layer(l);
				k_bytes =
					std::max(k_bytes, nkvh * kv_row_bytes(opts.kv_type_k, hd));
				v_bytes =
					std::max(v_bytes, nkvh * kv_row_bytes(opts.kv_type_v, hd));
			}
		}
		if (k_bytes == 0u && v_bytes == 0u) {
			k_bytes = static_cast<uint64_t>(cfg.n_kv_heads) *
			          kv_row_bytes(opts.kv_type_k, cfg.head_dim);
			v_bytes = static_cast<uint64_t>(cfg.n_kv_heads) *
			          kv_row_bytes(opts.kv_type_v, cfg.head_dim);
		}
	}
	const uint64_t per_token = std::max<uint64_t>(1u, std::max(k_bytes, v_bytes));
	const uint64_t blocks = std::max<uint64_t>(1u, max_buffer_bytes / (per_token * kKvBlockSize));
	const uint64_t cap = blocks * kKvBlockSize;
	if (pool_tokens <= cap)
		return pool_tokens;
	std::fprintf(stderr,
		     "DualGpuEngine: kv pool limited to %llu tokens (largest KV buffer would exceed the "
		     "device maxBufferLength of %llu bytes)\n",
		     static_cast<unsigned long long>(cap), static_cast<unsigned long long>(max_buffer_bytes));
	return static_cast<uint32_t>(cap);
}

/* `opts` with its prefill chunk replaced, for sizing the scratch a chunk of that many tokens needs. */
EngineOptions with_prefill_chunk(const EngineOptions &opts, uint32_t chunk)
{
	EngineOptions sized = opts;
	sized.prefill_chunk = chunk;
	return sized;
}

/*
 * Auto prefill chunk for the backend that runs prefill (EngineOptions::prefill_chunk left at its default).
 * `pool_tokens` is the KV pool already sized for that backend; `other_resident_bytes` is whatever else shares
 * its Metal working-set budget (e.g. a decode backend on the same device). The headroom is what remains of the
 * budget once the whole model, that KV pool and the default chunk's scratch are resident (HIP: the auto VRAM
 * budget; Metal: the working-set budget, unbounded when the device reports none). The chunk grows by powers
 * of two only while its extra scratch stays within a quarter of that headroom, so a model that fits at the
 * default chunk still fits, and one that barely fits keeps the default.
 */
uint32_t resolve_auto_prefill_chunk(AutoChunkDevice device, const ModelStore &store,
                                    const ModelConfig &cfg, const EngineOptions &opts,
                                    uint32_t effective_slots, uint32_t pool_tokens,
                                    uint64_t metal_budget_bytes, uint64_t other_resident_bytes,
                                    uint32_t layer_end = 0u, bool has_head = true,
                                    uint32_t moe_cache_slots = 0u)
{
	const uint32_t ceiling = auto_prefill_chunk_ceiling(device, cfg, opts.calibrated);
	if (ceiling <= kDefaultPrefillChunk)
		return kDefaultPrefillChunk;

	const uint32_t eff_layer_end =
		(layer_end > 0u) ? std::min(layer_end, cfg.n_layers) : cfg.n_layers;
	const uint32_t ctx_len = effective_context_len(cfg, opts);
	const EngineOptions base_opts = with_prefill_chunk(opts, kDefaultPrefillChunk);
	uint64_t headroom = std::numeric_limits<uint64_t>::max();
	if (device == AutoChunkDevice::Hip) {
		const uint64_t used =
			estimate_hip_resident_bytes(store, cfg, base_opts, ctx_len, effective_slots,
		                                    /*hist_slots=*/0u, 0u, eff_layer_end,
		                                    /*has_embed=*/true, has_head,
		                                    /*offloaded_experts=*/0u, moe_cache_slots) +
			static_cast<uint64_t>(pool_tokens) *
				count_paged_kv_layers(cfg, 0u, eff_layer_end) *
				kv_pool_token_bytes(cfg, base_opts) +
			estimate_scratch_vram_bytes(cfg, base_opts, /*experts_only=*/false,
		                                    has_head, ctx_len) +
			other_resident_bytes;
		const double budget = resolve_hip_budget_bytes(base_opts);
		headroom = (budget > static_cast<double>(used)) ? static_cast<uint64_t>(budget - static_cast<double>(used))
								: 0u;
	} else if (metal_budget_bytes > 0u) {
		MetalSideSpec side = full_model_side(store, cfg, effective_slots, 0u, pool_tokens,
		                                     moe_cache_slots);
		side.layer_end = eff_layer_end;
		side.has_head = has_head;
		const uint64_t used =
			estimate_metal_side_bytes(base_opts, side) + other_resident_bytes;
		headroom = (metal_budget_bytes > used) ? metal_budget_bytes - used : 0u;
	}
	return fit_auto_prefill_chunk(ceiling, headroom, [&](uint32_t chunk) {
		return estimate_scratch_vram_bytes(cfg, with_prefill_chunk(opts, chunk),
		                                   /*experts_only=*/false, has_head, ctx_len);
	});
}

bool store_has_mtp_block(const ModelStore &store, const ModelConfig &cfg)
{
	if (cfg.has_mtp())
		return true;
	if (store.find_tensor("blk." + std::to_string(cfg.mtp_layer_idx()) + ".nextn.eh_proj.weight") != nullptr)
		return true;
	if (store.find_tensor("blk.0.nextn.eh_proj.weight") != nullptr)
		return true;
	return false;
}

size_t compute_prefill_decode_slot_stride(const ModelConfig &cfg, const ComputeBackend *backend,
                                          uint32_t layer_end, uint32_t context_len)
{
	constexpr size_t kMaxFullSlot = 4u * 1024u * 1024u;
	size_t stride = MACRDNA_METAL_PAGE_SIZE;
	const uint32_t end = std::min(layer_end, cfg.n_layers);

	for (uint32_t l = 0; l < end; l++) {
		if (layer_kind_is_recurrent(cfg.layer_kind(l))) {
			stride = std::max(stride, backend->layer_state_bytes(l, 1u));
		} else {
			size_t full_bytes = backend->layer_state_bytes(l, context_len);
			size_t capped = std::min(full_bytes, kMaxFullSlot);
			size_t one_tok = backend->layer_state_bytes(l, 1u);
			stride = std::max(stride, std::max(capped, one_tok));
		}
	}
	return align_up(stride, MACRDNA_METAL_PAGE_SIZE);
}

} /* anonymous namespace */

static_assert(static_cast<uint32_t>(FitExecMode::SingleCpu)     == static_cast<uint32_t>(ExecMode::SingleCpu));
static_assert(static_cast<uint32_t>(FitExecMode::SingleMetal)   == static_cast<uint32_t>(ExecMode::SingleMetal));
static_assert(static_cast<uint32_t>(FitExecMode::SingleHip)     == static_cast<uint32_t>(ExecMode::SingleHip));
static_assert(static_cast<uint32_t>(FitExecMode::LayerSplit)    == static_cast<uint32_t>(ExecMode::LayerSplit));
static_assert(static_cast<uint32_t>(FitExecMode::Speculative)   == static_cast<uint32_t>(ExecMode::Speculative));
static_assert(static_cast<uint32_t>(FitExecMode::PrefillDecode) == static_cast<uint32_t>(ExecMode::PrefillDecode));
static_assert(static_cast<uint32_t>(FitExecMode::ExpertSplit)   == static_cast<uint32_t>(ExecMode::ExpertSplit));
static_assert(static_cast<uint32_t>(FitExecMode::SingleCuda) ==
              static_cast<uint32_t>(ExecMode::SingleCuda));
static_assert(static_cast<uint32_t>(FitExecMode::PrefillAccel) ==
              static_cast<uint32_t>(ExecMode::PrefillAccel));
static_assert(static_cast<uint32_t>(FitGpuChoice::Cpu)          == static_cast<uint32_t>(GpuChoice::Cpu));
static_assert(static_cast<uint32_t>(FitGpuChoice::Metal)        == static_cast<uint32_t>(GpuChoice::Metal));
static_assert(static_cast<uint32_t>(FitGpuChoice::Hip)          == static_cast<uint32_t>(GpuChoice::Hip));
static_assert(static_cast<uint32_t>(FitGpuChoice::Cuda) == static_cast<uint32_t>(GpuChoice::Cuda));

float resolve_auto_discrete_budget_gb(float requested_gb,
				      uint64_t total_vram_bytes,
				      float fallback_gb)
{
	if (requested_gb > 0.0f)
		return requested_gb;
	if (total_vram_bytes == 0u)
		return fallback_gb;
	return static_cast<float>(static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0 * 1024.0) *
				  kHipAutoBudgetShare);
}

float resolve_auto_hip_budget_gb(float requested_gb, uint64_t hip_total_vram_bytes)
{
	return fit_resolve_auto_hip_budget_gb(requested_gb, hip_total_vram_bytes);
}
float resolve_auto_cuda_budget_gb(float requested_gb, uint64_t cuda_total_vram_bytes)
{
	return fit_resolve_auto_cuda_budget_gb(requested_gb, cuda_total_vram_bytes);
}

uint64_t resolve_metal_budget_bytes(float requested_gb, uint64_t recommended_ws_bytes)
{
	return fit_resolve_metal_budget_bytes(requested_gb, recommended_ws_bytes);
}

int check_metal_working_set_preflight(uint64_t estimated_metal_bytes,
				      uint64_t metal_budget_bytes,
				      ExecMode mode,
				      uint32_t split_layer,
				      float expert_ratio,
				      std::string *err)
{
	if (metal_budget_bytes == 0u || estimated_metal_bytes <= metal_budget_bytes)
		return 0;
	constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
	char msg[512];
	std::snprintf(msg, sizeof(msg),
		      "Metal side needs %.2f GiB, budget is %.2f GiB; try --split-layer / --expert-ratio / "
		      "--context-len or --metal-vram-budget-gb (mode=%s split_layer=%u expert_ratio=%.2f)",
		      static_cast<double>(estimated_metal_bytes) / kGiB,
		      static_cast<double>(metal_budget_bytes) / kGiB, exec_mode_name(mode),
		      static_cast<unsigned>(split_layer), static_cast<double>(expert_ratio));
	set_err(err, msg);
	return -ENOMEM;
}

AutoChunkDevice auto_prefill_chunk_device(const EngineOptions &opts)
{
	switch (opts.mode) {
	case ExecMode::SingleHip:
		return AutoChunkDevice::Hip;
	case ExecMode::SingleMetal:
		return AutoChunkDevice::Metal;
	case ExecMode::PrefillDecode:
	case ExecMode::PrefillAccel:
		/* Only the prefill GPU runs remote prefill chunks; the decode GPU owns batched decode. */
		if (opts.prefill_gpu == GpuChoice::Hip)
			return AutoChunkDevice::Hip;
		if (opts.prefill_gpu == GpuChoice::Metal)
			return AutoChunkDevice::Metal;
		return AutoChunkDevice::None;
	default:
		return AutoChunkDevice::None;
	}
}

uint32_t auto_prefill_chunk_ceiling(AutoChunkDevice device, const ModelConfig &cfg,
                                    const CalibratedEngineOverrides &cal)
{
	const bool many_experts = cfg.n_experts >= 64u;
	switch (device) {
	case AutoChunkDevice::Hip:
		if (cal.hip_active) {
			const uint32_t c = many_experts ? cal.hip_prefill_chunk_moe
			                                : cal.hip_prefill_chunk_dense;
			if (c >= kDefaultPrefillChunk)
				return c;
		}
		return many_experts ? 2048u : 512u;
	case AutoChunkDevice::Metal:
		if (cal.metal_active) {
			const uint32_t c = many_experts ? cal.metal_prefill_chunk_moe
			                                : cal.metal_prefill_chunk_dense;
			if (c >= kDefaultPrefillChunk)
				return c;
		}
		return many_experts ? 512u : kDefaultPrefillChunk;
	case AutoChunkDevice::None:
		break;
	}
	return kDefaultPrefillChunk;
}

uint32_t auto_prefill_chunk_ceiling(AutoChunkDevice device, const ModelConfig &cfg)
{
	return auto_prefill_chunk_ceiling(device, cfg, CalibratedEngineOverrides{});
}

void apply_calibration_overrides_to_options(const CalibratedEngineOverrides &ov,
                                            const CalibrationExplicitFlags &explicit_flags,
                                            EngineOptions &opts)
{
	if (!ov.active)
		return;
	opts.calibrated = ov;
	/* Note: calibrated Metal matmul_path stays scoped to opts.calibrated and is applied
	 * only to GpuChoice::Metal backends inside DualGpuEngine::make_backend() so HIP/CUDA/CPU
	 * backends never receive an unsupported Metal-only MatmulPath::Mpp. */
	if (!explicit_flags.force_staged_set && ov.has_prefer_staged_tb5 && ov.prefer_staged_tb5)
		opts.force_staged = true;
	if (!explicit_flags.pd_min_prompt_tokens_set && ov.has_pd_min_prompt_tokens &&
	    ov.pd_min_prompt_tokens > 0u) {
		opts.pd_min_prompt_tokens = ov.pd_min_prompt_tokens;
	}
	if (ov.max_spec_concurrency > 0u)
		opts.hybrid_draft.max_spec_concurrency = ov.max_spec_concurrency;
}

void maybe_load_engine_calibration(const ModelStore &store, const ModelConfig &cfg,
                                   EngineOptions &opts)
{
	if (opts.no_calibration || opts.calibrated.active)
		return;
	if (!opts.auto_mode && opts.mode == ExecMode::SingleCpu)
		return;

	CalibrationExplicitFlags eff_flags = opts.explicit_flags;
	if (!eff_flags.cli_parsed) {
		/* Programmatic C++ callers: honor CINDER_NO_CALIBRATION and infer explicit overrides. */
		if (const char *env_nc = std::getenv("CINDER_NO_CALIBRATION");
		    env_nc && (std::strcmp(env_nc, "1") == 0 || std::strcmp(env_nc, "true") == 0)) {
			opts.no_calibration = true;
			return;
		}
		if (opts.matmul_path != MatmulPath::Auto)
			eff_flags.matmul_path_set = true;
		if (opts.force_staged)
			eff_flags.force_staged_set = true;
		if (opts.split_layer > 0u)
			eff_flags.split_layer_set = true;
		if (opts.expert_ratio > 0.0f)
			eff_flags.expert_ratio_set = true;
		if (opts.prefill_chunk_explicit ||
		    (opts.prefill_chunk > 0u && opts.prefill_chunk != kDefaultPrefillChunk)) {
			eff_flags.prefill_chunk_set = true;
		}
		/* Programmatic EngineOptions defaults pd_min_prompt_tokens to 0 (always offload). */
		eff_flags.pd_min_prompt_tokens_set = true;
	}

	const std::string cal_path =
		opts.calibration_path.empty() ? default_calibration_path() : opts.calibration_path;
	if (cal_path.empty())
		return;
	CalibrationProfile cal_prof;
	std::string cal_err;
	const int crc = load_calibration_profile(cal_path, cal_prof, &cal_err);
	if (crc != 0) {
		if (crc != -ENOENT) {
			std::fprintf(stderr, "[cinder] calibration ignored (%s): %s\n",
			             cal_path.c_str(), cal_err.c_str());
		}
		return;
	}

	bool hip_avail = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	const bool needs_hip_probe =
		(opts.auto_mode && opts.auto_policy != AutoPolicy::MetalOnly) ||
		(!opts.auto_mode && opts.mode != ExecMode::SingleMetal &&
	         opts.mode != ExecMode::SingleCuda);
	if (needs_hip_probe && cal_prof.host.hip_present)
		hip_avail = probe_hip_device_vram(opts.hip_lib_path, hip_total, hip_free);

	const CalibrationHostFingerprint live_fp =
		detect_local_host_fingerprint(hip_avail, "", hip_total, 0u);
	const CalibrationMatchResult match = match_calibration_hardware(cal_prof.host, live_fp);
	if (!match.metal_matches)
		return;

	ModelFootprint cal_fp;
	std::string model_key;
	if (inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, cal_fp,
	                                  opts.state_format) == 0) {
		model_key = make_calibration_model_key(cal_fp.arch, cal_fp.weight_format_label,
		                                       cal_fp.n_layers, cal_fp.d_model,
		                                       cal_fp.total_weight_bytes, opts.model_path);
	}
	const CalibratedEngineOverrides ov =
		resolve_calibrated_overrides(cal_prof, match, model_key, eff_flags);
	apply_calibration_overrides_to_options(ov, eff_flags, opts);
}

uint32_t fit_auto_prefill_chunk(uint32_t ceiling,
				uint64_t headroom_bytes,
				const std::function<uint64_t(uint32_t)> &scratch_bytes)
{
	if (ceiling <= kDefaultPrefillChunk)
		return kDefaultPrefillChunk;
	const uint64_t base   = scratch_bytes(kDefaultPrefillChunk);
	const uint64_t budget = headroom_bytes / 4u;
	for (uint32_t chunk = ceiling; chunk > kDefaultPrefillChunk; chunk >>= 1) {
		const uint64_t need = scratch_bytes(chunk);
		if (need <= base || need - base <= budget)
			return chunk;
	}
	return kDefaultPrefillChunk;
}

uint32_t clamp_auto_prefill_chunk(uint32_t chunk, uint32_t backend_cap_tokens)
{
	if (backend_cap_tokens == 0u || chunk <= backend_cap_tokens)
		return chunk;
	/* Below the default chunk there is nothing to gain: its grouped launches already exceed the cap. */
	return std::min(chunk, std::max(kDefaultPrefillChunk, backend_cap_tokens));
}

uint32_t resolve_split_layer(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts)
{
	if (cfg.n_layers < 2u)
		return cfg.n_layers;
	if (opts.split_layer > 0u && opts.split_layer < cfg.n_layers)
		return opts.split_layer;

	auto pick_clean_inkling2_split = [&](uint32_t target, auto &&fits) -> uint32_t {
		const uint32_t cands[2] = {cfg.inkling2.loop_start, cfg.inkling2.loop_end};
		uint32_t best = 0u;
		uint32_t best_dist = UINT32_MAX;
		for (uint32_t c : cands) {
			if (c == 0u || c >= cfg.n_layers || !fits(c))
				continue;
			const uint32_t dist = (c >= target) ? (c - target) : (target - c);
			if (best == 0u || dist < best_dist) {
				best = c;
				best_dist = dist;
			}
		}
		return best;
	};

	const uint32_t kv_split_cap =
		cfg.has_kv_sharing() ? std::min(cfg.n_layers - 1u, cfg.first_kv_producer_layer())
				     : (cfg.n_layers - 1u);
	const bool first_is_hip  = (opts.first_gpu == GpuChoice::Hip);
	const bool second_is_hip = (opts.second_gpu == GpuChoice::Hip);
	if (first_is_hip == second_is_hip) {
		const uint32_t half =
			std::min(kv_split_cap, std::max<uint32_t>(1u, cfg.n_layers / 2u));
		if (cfg.is_inkling2()) {
			const uint32_t clean = pick_clean_inkling2_split(half, [](uint32_t) { return true; });
			if (clean > 0u)
				return clean;
		}
		return half;
	}
	const double budget_bytes = resolve_hip_budget_bytes(opts);
	const uint32_t ctx_len    = effective_context_len(cfg, opts);
	const uint32_t n_slots    = effective_batch_slots(opts);
	const uint32_t hist_slots = (opts.mode == ExecMode::Speculative)
				    ? spec_max_verify_rows(opts) : 0u;
	const uint32_t max_split = std::max<uint32_t>(1u, kv_split_cap);

	const std::vector<uint64_t> per_layer_w = estimate_layer_bytes(store, cfg);
	std::vector<uint64_t> per_layer_total(cfg.n_layers, 0u);
	uint64_t all_layers_bytes = 0u;
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		const uint64_t st_b = estimate_layer_state_vram_bytes(
			cfg, l, ctx_len, hist_slots, n_slots, opts);
		per_layer_total[l] = per_layer_w[l] + st_b;
		all_layers_bytes += per_layer_total[l];
	}

	const uint64_t scratch_bytes = estimate_scratch_vram_bytes(
		cfg, opts, /*experts_only=*/false, /*has_head=*/second_is_hip, ctx_len);

	if (first_is_hip) {
		uint64_t fixed_bytes = scratch_bytes;
		if (const TensorView *emb = store.find_tensor("token_embd.weight"))
			fixed_bytes += emb->total_nbytes();

		const double hip_share =
			(opts.calibrated.hip_active && opts.calibrated.hip_split_ratio > 0.0f)
				? static_cast<double>(opts.calibrated.hip_split_ratio)
				: 0.35;
		const uint32_t bw_target = std::clamp<uint32_t>(
			static_cast<uint32_t>(
				std::lround(hip_share * static_cast<double>(cfg.n_layers))),
			1u, max_split);
		if (cfg.is_inkling2()) {
			auto fits_fwd = [&](uint32_t c) {
				uint64_t sum = fixed_bytes;
				for (uint32_t l = 0u; l < c; l++)
					sum += per_layer_total[l];
				return static_cast<double>(sum) <= budget_bytes;
			};
			const uint32_t clean = pick_clean_inkling2_split(bw_target, fits_fwd);
			if (clean > 0u)
				return clean;
		}

		if (static_cast<double>(fixed_bytes + all_layers_bytes) <= budget_bytes)
			return bw_target;

		uint64_t accum = fixed_bytes;
		uint32_t split = 0u;
		for (uint32_t l = 0; l < max_split; l++) {
			if (static_cast<double>(accum + per_layer_total[l]) > budget_bytes)
				break;
			accum += per_layer_total[l];
			split = l + 1u;
		}
		return std::clamp<uint32_t>(split, 1u, max_split);
	}

	/* second_is_hip && !first_is_hip: HIP hosts tail layers [split, n_layers) + head */
	const uint64_t fixed_bytes = scratch_bytes +
				     estimate_head_weight_bytes(store, cfg, /*has_embed=*/false);
	const double hip_share =
		(opts.calibrated.hip_active && opts.calibrated.hip_split_ratio > 0.0f)
			? static_cast<double>(opts.calibrated.hip_split_ratio)
			: 0.35;
	const uint32_t hip_target = std::clamp<uint32_t>(
		static_cast<uint32_t>(std::lround(hip_share * static_cast<double>(cfg.n_layers))),
		1u, max_split);
	const uint32_t split_target = std::clamp<uint32_t>(cfg.n_layers - hip_target, 1u, max_split);
	if (cfg.is_inkling2()) {
		auto fits_rev = [&](uint32_t c) {
			uint64_t sum = fixed_bytes;
			for (uint32_t l = c; l < cfg.n_layers; l++)
				sum += per_layer_total[l];
			return static_cast<double>(sum) <= budget_bytes;
		};
		const uint32_t clean = pick_clean_inkling2_split(split_target, fits_rev);
		if (clean > 0u)
			return clean;
	}

	if (static_cast<double>(fixed_bytes + all_layers_bytes) <= budget_bytes)
		return split_target;

	uint64_t accum = fixed_bytes;
	uint32_t hip_layers = 0u;
	for (uint32_t l = cfg.n_layers; l-- > 1u; ) {
		if (static_cast<double>(accum + per_layer_total[l]) > budget_bytes)
			break;
		accum += per_layer_total[l];
		hip_layers++;
	}
	hip_layers = std::clamp<uint32_t>(hip_layers, 1u, max_split);
	return std::clamp<uint32_t>(cfg.n_layers - hip_layers, 1u, max_split);
}

uint32_t resolve_prefill_accel_split_layer(const ModelStore &store, const ModelConfig &cfg,
                                           const EngineOptions &opts, uint64_t prefill_budget_bytes)
{
	if (cfg.n_layers < 2u)
		return 0u;
	if (opts.split_layer > 0u)
		return (opts.split_layer < cfg.n_layers) ? opts.split_layer : 0u;
	if (prefill_budget_bytes == 0u)
		return std::max<uint32_t>(1u, cfg.n_layers / 2u);

	const uint32_t ctx_len = effective_context_len(cfg, opts);
	const uint32_t kv_toks = (opts.kv_pool_tokens > 0u) ? opts.kv_pool_tokens : ctx_len;
	EngineOptions sized_opts = with_prefill_chunk(
		opts, (opts.prefill_chunk > 0u) ? opts.prefill_chunk : kDefaultPrefillChunk);
	sized_opts.max_batch_size = 1u;
	const bool discrete_prefill =
		(opts.prefill_gpu == GpuChoice::Hip || opts.prefill_gpu == GpuChoice::Cuda);
	const uint64_t kv_tok_bytes = kv_pool_token_bytes(cfg, sized_opts);
	const uint64_t scratch_bytes = estimate_scratch_vram_bytes(
		cfg, sized_opts, /*experts_only=*/false, /*has_head=*/false, ctx_len);

	for (uint32_t k = cfg.n_layers - 1u; k >= 1u; k--) {
		uint64_t bytes = 0u;
		if (discrete_prefill) {
			bytes = estimate_hip_resident_bytes(
					store, cfg, sized_opts, ctx_len, /*effective_slots=*/1u,
					/*hist_slots=*/0u, 0u, k, /*has_embed=*/true,
					/*has_head=*/false, /*offloaded_experts=*/0u) +
			        static_cast<uint64_t>(kv_toks) * count_paged_kv_layers(cfg, 0u, k) *
			                kv_tok_bytes +
			        scratch_bytes;
		} else {
			MetalSideSpec side = full_model_side(store, cfg, /*n_slots=*/1u,
			                                     /*hist_slots=*/0u, kv_toks);
			side.layer_end = k;
			side.has_head = false;
			bytes = estimate_metal_side_bytes(sized_opts, side);
		}
		if (bytes <= prefill_budget_bytes)
			return k;
	}
	return 0u;
}

uint32_t resolve_hip_experts(const ModelStore &store,
			     const ModelConfig &cfg,
			     const EngineOptions &opts)
{
	const uint32_t max_exp = (cfg.n_experts > 1u) ? (cfg.n_experts - 1u) : 1u;
	const bool has_cal_split =
		opts.calibrated.hip_active && opts.calibrated.hip_split_ratio > 0.0f;
	const double cal_hip_share =
		has_cal_split ? static_cast<double>(opts.calibrated.hip_split_ratio) : 0.35;
	double ratio = cal_hip_share;

	if (std::isfinite(opts.expert_ratio) && opts.expert_ratio > 0.0f) {
		ratio = std::clamp(static_cast<double>(opts.expert_ratio), 0.0, 1.0);
	} else {
		const bool first_is_hip  = (opts.first_gpu == GpuChoice::Hip);
		const bool second_is_hip = (opts.second_gpu == GpuChoice::Hip);
		const uint64_t total_exp_bytes = estimate_total_expert_bytes(store, cfg.n_layers);

		if (total_exp_bytes > 0u && first_is_hip != second_is_hip) {
			const double budget_bytes = resolve_hip_budget_bytes(opts);
			const uint32_t ctx_len    = effective_context_len(cfg, opts);

			if (second_is_hip) {
				/* HIP is expert worker: fits worker experts + expert-only scratch */
				const uint64_t scratch_b = estimate_scratch_vram_bytes(
					cfg, opts, /*experts_only=*/true, /*has_head=*/false, ctx_len);
				const double avail = std::max(0.0, budget_bytes - static_cast<double>(scratch_b));
				ratio = std::min(cal_hip_share,
				                 avail / static_cast<double>(total_exp_bytes));
			} else {
				/* HIP is trunk: hosts embed, head, non-expert layer weights, states, scratch + local experts */
				uint64_t trunk_fixed = estimate_scratch_vram_bytes(
					cfg, opts, /*experts_only=*/false, /*has_head=*/true, ctx_len);
				if (const TensorView *emb = store.find_tensor("token_embd.weight"))
					trunk_fixed += emb->total_nbytes();
				trunk_fixed += estimate_head_weight_bytes(store, cfg, /*has_embed=*/true);

				const std::vector<uint64_t> per_layer_w = estimate_layer_bytes(store, cfg);
				const uint32_t n_slots = effective_batch_slots(opts);
				uint64_t all_layer_w = 0u;
				for (uint32_t l = 0; l < cfg.n_layers; l++) {
					all_layer_w += per_layer_w[l];
					trunk_fixed += estimate_layer_state_vram_bytes(
						cfg, l, ctx_len, 0u, n_slots, opts);
				}
				if (all_layer_w > total_exp_bytes)
					trunk_fixed += (all_layer_w - total_exp_bytes);

				const double avail_for_hip_exp = std::max(
					0.0, budget_bytes - static_cast<double>(trunk_fixed));
				const double max_hip_frac = std::clamp(
					avail_for_hip_exp / static_cast<double>(total_exp_bytes), 0.0, 1.0);
				/* Worker ratio must absorb whatever experts do not fit in HIP trunk VRAM */
				const double min_worker_ratio = 1.0 - max_hip_frac;
				const double target_worker =
					has_cal_split ? (1.0 - cal_hip_share) : 0.35;
				ratio = std::max(target_worker, min_worker_ratio);
			}
		}
	}

	const long n = std::lround(ratio * static_cast<double>(cfg.n_experts));
	const uint32_t clamped = (n <= 1) ? 1u : std::min<uint32_t>(static_cast<uint32_t>(n), max_exp);
	return clamped;
}

void DualGpuEngine::sync_backends()
{
	if (primary_) {
		(void)primary_->bind_thread();
		(void)primary_->sync();
	}
	if (secondary_) {
		(void)secondary_->bind_thread();
		(void)secondary_->sync();
	}
}

void DualGpuEngine::shutdown()
{
	/* Stop execution worker before draining GPU queues and tearing down shared arena / backends */
	destroy_exec_state();
	/*
	 * Drain all GPU queues BEFORE resetting the ring or releasing the shared
	 * zero-copy arena (macrdna_metal_ring_reset / macrdna_metal_buf_destroy
	 * require idle GPUs so no in-flight DMA/compute touches r9700_gpuva or MTLBuffer).
	 */
	sync_backends();
	/* Strict reverse teardown: ring -> shared buf -> backends -> metal ctx -> ggufs */
	if (ring_) {
		(void)macrdna_metal_ring_reset(ring_);
		(void)macrdna_metal_ring_destroy(ring_);
		ring_ = nullptr;
	}
	if (shared_) {
		(void)macrdna_metal_buf_destroy(shared_);
		shared_ = nullptr;
	}
	secondary_.reset();
	primary_.reset();
	if (vision_backend_) {
		vision_backend_->unload();
		vision_backend_.reset();
	}
	vision_embed_cache_.reset();
	vision_cfg_ = VisionConfig{};
	vision_model_fp_.fill(0u);
	if (audio_vlm_backend_) {
		audio_vlm_backend_->unload();
		audio_vlm_backend_.reset();
	}
	audio_embed_cache_.reset();
	if (mctx_) {
		macrdna_metal_ctx_destroy(mctx_);
		mctx_ = nullptr;
	}
	draft_store_.reset();
	store_.reset();
	encoder_heads_ = EncoderHeadWeights{};
	if (kv_swap_store_) {
		kv_swap_store_->close();
		kv_swap_store_.reset();
	}
	if (prefix_cache_) {
		/* GPU / DART allocations are already released above; stop starting new SSD
		 * snapshot writes after 5 s (an in-flight write runs to completion). */
		(void)prefix_cache_->flush_to_disk(5000u);
		prefix_cache_.reset();
	}
	prefix_ns_hash_.fill(0u);
	prefix_portable_pure_kv_    = false;
	shared_zero_copy_           = false;
	effective_slots_            = 1u;
	resolved_split_layer_       = 0u;
	inkling2_segments_.clear();
	resolved_hip_experts_       = 0u;
	expert_in_offset_           = 0u;
	expert_route_offset_        = 0u;
	expert_out_offset_          = 0u;
	prefill_decode_slot_stride_ = 0u;
	same_gpu_spec_              = false;
	dflash2_tap_layers_.clear();
	eagle3_tap_layers_.clear();
	spec_hold_cost_curve_.reset();
	effective_kv_seq_limit_     = 0u;
	{
		std::lock_guard<std::mutex> lk(kv_stats_mu_);
		cached_kv_stats_ = KvPoolStats{};
		cached_moe_cache_stats_ = MoeCacheStats{};
		cached_ls_pipe_stats_ = LayerSplitPipeStats{};
	}
	{
		std::lock_guard<std::mutex> lk(jlens_mu_);
		active_jlens_.reset();
	}
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		lora_registry_.clear();
		next_lora_id_ = 1u;
		lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
}

std::string DualGpuEngine::vision_device_name() const
{
	return vision_backend_ ? vision_backend_->device_name() : std::string();
}

size_t DualGpuEngine::vision_memory_bytes() const
{
	return vision_backend_ ? vision_backend_->memory_bytes() : 0u;
}

VisionEmbedCacheStats DualGpuEngine::vision_embed_cache_stats() const
{
	return vision_embed_cache_ ? vision_embed_cache_->stats() : VisionEmbedCacheStats{};
}

std::string DualGpuEngine::audio_vlm_device_name() const
{
	return audio_vlm_backend_ ? audio_vlm_backend_->device_name() : std::string();
}

size_t DualGpuEngine::audio_vlm_memory_bytes() const
{
	return audio_vlm_backend_ ? audio_vlm_backend_->memory_bytes() : 0u;
}

AudioEmbedCacheStats DualGpuEngine::audio_embed_cache_stats() const
{
	return audio_embed_cache_ ? audio_embed_cache_->stats() : AudioEmbedCacheStats{};
}

PrefixCacheStats DualGpuEngine::prefix_cache_stats() const
{
	return prefix_cache_ ? prefix_cache_->stats() : PrefixCacheStats{};
}

void DualGpuEngine::clear_prefix_cache()
{
	if (prefix_cache_)
		prefix_cache_->clear();
	if (!exec_has_work()) {
		if (primary_ && primary_->bind_thread() == 0)
			primary_->reset_state();
		if (secondary_ && secondary_->bind_thread() == 0)
			secondary_->reset_state();
		refresh_kv_pool_stats();
	}
}

void DualGpuEngine::set_active_jlens(std::shared_ptr<const scope::LoadedJlens> jlens)
{
	std::lock_guard<std::mutex> lk(jlens_mu_);
	active_jlens_ = std::move(jlens);
}

std::shared_ptr<const scope::LoadedJlens> DualGpuEngine::active_jlens() const
{
	std::lock_guard<std::mutex> lk(jlens_mu_);
	return active_jlens_;
}

uint32_t DualGpuEngine::compute_effective_kv_seq_limit() const
{
	if (cfg_.is_bidirectional())
		return (cfg_.max_seq_len > 0u) ? std::min(opts_.context_len, cfg_.max_seq_len)
		                               : opts_.context_len;
	uint32_t min_total = 0u;
	if (primary_) {
		const KvPoolStats ps = primary_->kv_pool_stats();
		const uint32_t cap = std::max(ps.total_blocks, ps.max_blocks);
		if (cap > 0u)
			min_total = cap;
	}
	if ((opts_.mode == ExecMode::LayerSplit || opts_.mode == ExecMode::PrefillDecode ||
	     opts_.mode == ExecMode::PrefillAccel ||
	     (opts_.mode == ExecMode::Speculative && opts_.draft_mode == DraftMode::External)) &&
	    secondary_) {
		const KvPoolStats ss = secondary_->kv_pool_stats();
		const uint32_t cap = std::max(ss.total_blocks, ss.max_blocks);
		if (cap > 0u)
			min_total = (min_total > 0u) ? std::min(min_total, cap) : cap;
	}
	if (min_total == 0u)
		return opts_.context_len;
	const uint64_t pool_toks = static_cast<uint64_t>(min_total) * kKvBlockSize;
	return static_cast<uint32_t>(std::min<uint64_t>(opts_.context_len, pool_toks));
}

void DualGpuEngine::refresh_kv_pool_stats()
{
	KvPoolStats st{};
	if (opts_.mode == ExecMode::PrefillDecode || opts_.mode == ExecMode::PrefillAccel) {
		if (secondary_)
			st = secondary_->kv_pool_stats();
	} else if (primary_) {
		st = primary_->kv_pool_stats();
		if (st.total_blocks == 0u && opts_.mode == ExecMode::LayerSplit && secondary_) {
			KvPoolStats sec = secondary_->kv_pool_stats();
			if (sec.total_blocks > 0u)
				st = sec;
		}
	}
	MoeCacheStats mcs{};
	auto merge_moe = [&](const MoeCacheStats &s) {
		if (!s.enabled)
			return;
		if (!mcs.enabled) {
			mcs = s;
			return;
		}
		mcs.cache_vram_bytes += s.cache_vram_bytes;
		mcs.hits += s.hits;
		mcs.misses += s.misses;
		mcs.evictions += s.evictions;
		mcs.cpu_cold_evals += s.cpu_cold_evals;
		mcs.stream_bytes += s.stream_bytes;
		mcs.waves_total += s.waves_total;
		if (opts_.mode == ExecMode::ExpertSplit) {
			mcs.total_local_experts += s.total_local_experts;
			mcs.slots_per_layer += s.slots_per_layer;
			mcs.n_cached_layers = std::max(mcs.n_cached_layers, s.n_cached_layers);
		} else {
			mcs.n_cached_layers += s.n_cached_layers;
			mcs.slots_per_layer = std::min(mcs.slots_per_layer, s.slots_per_layer);
		}
	};
	if (primary_)
		merge_moe(primary_->moe_cache_stats());
	if (secondary_)
		merge_moe(secondary_->moe_cache_stats());

	std::lock_guard<std::mutex> lk(kv_stats_mu_);
	cached_kv_stats_ = st;
	cached_moe_cache_stats_ = mcs;
}

KvPoolRuntimeStats DualGpuEngine::kv_pool_stats() const
{
	KvPoolRuntimeStats out{};
	{
		std::lock_guard<std::mutex> lk(kv_stats_mu_);
		out.pool = cached_kv_stats_;
	}
	out.preemptions = exec_preemptions_total();
	return out;
}

KvSwapStats DualGpuEngine::kv_swap_stats() const
{
	return kv_swap_store_ ? kv_swap_store_->stats() : KvSwapStats{};
}

MoeCacheStats DualGpuEngine::moe_cache_stats() const
{
	std::lock_guard<std::mutex> lk(kv_stats_mu_);
	return cached_moe_cache_stats_;
}

LayerSplitPipeStats DualGpuEngine::layer_split_pipe_stats() const
{
	std::lock_guard<std::mutex> lk(kv_stats_mu_);
	return cached_ls_pipe_stats_;
}

std::unique_ptr<ComputeBackend> DualGpuEngine::make_backend(GpuChoice choice, std::string *err)
{
	std::unique_ptr<ComputeBackend> b;

	switch (choice) {
	case GpuChoice::Cpu:
		b = cfg_.is_inkling2() ? create_inkling2_cpu_backend() : create_cpu_backend();
		if (!b)
			set_err(err, "create_cpu_backend returned null");
		break;

	case GpuChoice::Metal:
		if (!mctx_) {
			int rc = macrdna_metal_ctx_create(&mctx_);
			if (rc != 0 || !mctx_) {
				set_err(err, "macrdna_metal_ctx_create failed (" + std::to_string(rc) + ")");
				return nullptr;
			}
		}
		b = cfg_.is_inkling2() ? create_inkling2_metal_backend(mctx_) : create_metal_backend(mctx_);
		if (!b)
			set_err(err, "create_metal_backend returned null");
		break;

	case GpuChoice::Hip:
		b = cfg_.is_inkling2() ? create_inkling2_hip_backend(opts_.hip_lib_path, opts_.hsaco_path)
				       : create_hip_backend(opts_.hip_lib_path, opts_.hsaco_path);
		if (!b)
			set_err(err, "create_hip_backend returned null");
		break;
	case GpuChoice::Cuda:
		b = cfg_.is_inkling2() ? create_inkling2_cuda_backend(opts_.cuda_lib_path, opts_.cubin_path)
				       : create_cuda_backend(opts_.cuda_lib_path, opts_.cubin_path);
		if (!b)
			set_err(err, "create_cuda_backend returned null");
		break;


	default:
		set_err(err, "unknown GpuChoice");
		return nullptr;
	}

	if (!b)
		return nullptr;

	MatmulPath backend_matmul = opts_.matmul_path;
	bool cal_matmul_applied = false;
	if (choice == GpuChoice::Metal && !opts_.explicit_flags.matmul_path_set &&
	    opts_.matmul_path == MatmulPath::Auto && opts_.calibrated.metal_active &&
	    opts_.calibrated.has_matmul_path) {
		if (opts_.calibrated.matmul_path == "mpp") {
			backend_matmul = MatmulPath::Mpp;
			cal_matmul_applied = true;
		} else if (opts_.calibrated.matmul_path == "wmma") {
			backend_matmul = MatmulPath::Wmma;
			cal_matmul_applied = true;
		}
	}
	int rc = b->set_matmul_path(backend_matmul);
	if (rc == -ENOTSUP && cal_matmul_applied) {
		/* Calibrated Metal path unavailable (e.g., Metal 4 library absent): fall back to Auto. */
		rc = b->set_matmul_path(MatmulPath::Auto);
	}
	if (rc != 0) {
		set_err(err, std::string("--matmul-path ") + matmul_path_name(backend_matmul) +
		                     " unsupported on " + b->device_name() + " (" +
		                     std::to_string(rc) + ")");
		return nullptr;
	}
	b->set_hip_graph_enabled(choice == GpuChoice::Cuda ? opts_.enable_cuda_graph : opts_.enable_hip_graph);
	b->set_head_screen_mode(opts_.head_screen);
	/* The INT8 kernels must stay above every verify pass and batched decode, so only prompt chunks take them. */
	b->set_fast_prefill(opts_.fast_prefill
				    ? std::max({kFastPrefillMinTokens, spec_max_verify_rows(opts_) + 1u, kMaxBatchSlots + 1u})
				    : 0u);
	return b;
}

int DualGpuEngine::alloc_shared_arena(size_t arena_bytes,
				      uint32_t slot_count,
				      size_t slot_stride,
				      std::string *err)
{
	if (slot_count == 0u || slot_count > MACRDNA_METAL_RING_MAX_SLOTS) {
		set_err(err, "invalid ring slot_count");
		return -EINVAL;
	}

	slot_stride = align_up(std::max<size_t>(slot_stride, MACRDNA_METAL_PAGE_SIZE),
			       MACRDNA_METAL_PAGE_SIZE);
	const size_t min_arena = slot_stride * static_cast<size_t>(slot_count);
	arena_bytes = align_up(std::max(arena_bytes, min_arena), MACRDNA_METAL_PAGE_SIZE);

	if (!mctx_) {
		int rc = macrdna_metal_ctx_create(&mctx_);
		if (rc != 0 || !mctx_) {
			set_err(err, "macrdna_metal_ctx_create failed for shared arena (" +
					     std::to_string(rc) + ")");
			return rc != 0 ? rc : -ENODEV;
		}
	}

	const struct macrdna_metal_hip_fns *hip_fns = nullptr;
	if (primary_ && primary_->hip_alloc_fns())
		hip_fns = primary_->hip_alloc_fns();
	else if (secondary_ && secondary_->hip_alloc_fns())
		hip_fns = secondary_->hip_alloc_fns();

	const uint32_t flags = opts_.force_staged
				       ? MACRDNA_METAL_FLAG_FORCE_STAGED
				       : MACRDNA_METAL_FLAG_ALLOW_STAGED;

	int rc = 0;
	if (hip_fns) {
		rc = macrdna_metal_hip_alloc(mctx_, hip_fns, arena_bytes, flags, &shared_);
		if (rc != 0) {
			set_err(err, "macrdna_metal_hip_alloc failed (" + std::to_string(rc) + ")");
			return rc;
		}
	} else {
		void *ptr = mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE,
				 MAP_PRIVATE | MAP_ANON, -1, 0);
		if (ptr == MAP_FAILED) {
			set_err(err, "mmap failed for host shared arena");
			return -ENOMEM;
		}
		std::memset(ptr, 0, arena_bytes);
		rc = macrdna_metal_buf_wrap(mctx_, ptr, 0u, arena_bytes, flags,
					   munmap_backing_free, nullptr, &shared_);
		if (rc != 0) {
			(void)munmap(ptr, arena_bytes);
			set_err(err, "macrdna_metal_buf_wrap failed (" + std::to_string(rc) + ")");
			return rc;
		}
	}

	rc = macrdna_metal_ring_create_for_buf(shared_, slot_count, slot_stride, &ring_);
	if (rc != 0) {
		(void)macrdna_metal_buf_destroy(shared_);
		shared_ = nullptr;
		set_err(err, "macrdna_metal_ring_create_for_buf failed (" + std::to_string(rc) + ")");
		return rc;
	}

	if (shared_) {
		struct macrdna_metal_buf_info info;
		if (macrdna_metal_buf_get_info(shared_, &info) == 0)
			shared_zero_copy_ = info.is_zero_copy;
	}
	return 0;
}

int DualGpuEngine::init(const EngineOptions &opts, std::string *err)
{
	shutdown();
	opts_ = opts;

	if (opts_.model_path.empty()) {
		set_err(err, "model_path is empty");
		return -EINVAL;
	}
	if (!std::isfinite(opts_.hip_vram_budget_gb) || opts_.hip_vram_budget_gb < 0.0f) {
		set_err(err, "hip_vram_budget_gb must be finite and >= 0 (0 = auto)");
		return -EINVAL;
	}
	if (!std::isfinite(opts_.cuda_vram_budget_gb) || opts_.cuda_vram_budget_gb < 0.0f) {
		set_err(err, "cuda_vram_budget_gb must be finite and >= 0 (0 = auto)");
		return -EINVAL;
	}
	if (!std::isfinite(opts_.metal_vram_budget_gb) || opts_.metal_vram_budget_gb < 0.0f) {
		set_err(err, "metal_vram_budget_gb must be finite and >= 0 (0 = auto)");
		return -EINVAL;
	}
	if (!std::isfinite(opts_.expert_ratio) || opts_.expert_ratio < 0.0f ||
	    opts_.expert_ratio > 1.0f) {
		set_err(err, "expert_ratio must be finite and in [0, 1]");
		return -EINVAL;
	}
	if (!kv_type_is_valid(opts_.kv_type_k) || !kv_type_is_valid(opts_.kv_type_v)) {
		set_err(err, "invalid KV cache type");
		return -EINVAL;
	}
	if (!recurrent_state_format_is_valid_live(opts_.state_format)) {
		set_err(err, "invalid live recurrent state_format (expected fp32 or bf16)");
		return -EINVAL;
	}
	if (!recurrent_state_format_is_valid_cached(opts_.resolved_cached_state_format())) {
		set_err(err, "invalid cached_state_format (expected fp32, bf16 or q8_0)");
		return -EINVAL;
	}
	if (opts_.prefill_chunk == 0u)
		opts_.prefill_chunk = kDefaultPrefillChunk;
	if (opts_.draft_tokens == 0u)
		opts_.draft_tokens = 4u;

	if (opts_.mode == ExecMode::Speculative && opts_.draft_mode == DraftMode::Ngram)
		opts_.draft_gpu = opts_.target_gpu;
	const bool cuda_in_dual_mode =
		(opts_.mode == ExecMode::LayerSplit &&
	         (opts_.first_gpu == GpuChoice::Cuda || opts_.second_gpu == GpuChoice::Cuda)) ||
		(opts_.mode == ExecMode::ExpertSplit &&
	         (opts_.first_gpu == GpuChoice::Cuda || opts_.second_gpu == GpuChoice::Cuda)) ||
		((opts_.mode == ExecMode::PrefillDecode || opts_.mode == ExecMode::PrefillAccel) &&
	         (opts_.prefill_gpu == GpuChoice::Cuda || opts_.decode_gpu == GpuChoice::Cuda)) ||
		(opts_.mode == ExecMode::Speculative && opts_.draft_mode != DraftMode::Ngram &&
	         !(opts_.draft_mode == DraftMode::Eagle3 && opts_.draft_gpu == GpuChoice::Cuda &&
	           opts_.target_gpu == GpuChoice::Cuda) &&
	         (opts_.draft_gpu == GpuChoice::Cuda || opts_.target_gpu == GpuChoice::Cuda));
	if (cuda_in_dual_mode) {
		set_err(err, std::string("CUDA backend supports single-cuda mode only; ") +
				     exec_mode_name(opts_.mode) + " is unsupported");
		return -ENOTSUP;
	}

	int rc = open_model_store(opts_.model_path, store_, err);
	if (rc != 0 || !store_) {
		shutdown();
		return rc != 0 ? rc : -EIO;
	}

	rc = store_->parse_model_config(cfg_, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}

	rc = store_->load_tokenizer(tok_, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}
	if (!opts_.chat_template_file.empty()) {
		rc = tok_.load_chat_template_file(opts_.chat_template_file, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
	}

	rc = encoder_load_head_weights(*store_, cfg_, encoder_heads_, err);
	if (rc != 0) {
		shutdown();
		return rc;
	}

	if (!cfg_.is_bidirectional() && !kv_types_fit_model(cfg_, opts_)) {
		set_err(err, cfg_.uses_mla()
				     ? "quantized KV cache (q8_0/q4_0/tq4/tq3) requires the compressed MLA row "
				       "(kv_lora_rank + qk_rope_head_dim) to be a multiple of 32 elements"
				     : "quantized KV cache (q8_0/q4_0/tq4/tq3) requires head_dim % 32 == 0");
		shutdown();
		return -EINVAL;
	}
	if (!state_formats_fit_model(cfg_, opts_)) {
		set_err(err, "cached recurrent state format (q8_0) requires recurrent state element count % 32 == 0");
		shutdown();
		return -EINVAL;
	}

	if (opts_.vision_gpu != VisionGpuChoice::Disabled) {
		std::unique_ptr<ModelStore> mmproj_store;
		const ModelStore *vstore = nullptr;
		std::string verr;
		if (!opts_.mmproj_path.empty()) {
			rc = open_model_store(opts_.mmproj_path, mmproj_store, &verr);
			if (rc != 0 || !mmproj_store) {
				set_err(err, "failed to open mmproj '" + opts_.mmproj_path + "': " + verr);
				shutdown();
				return rc != 0 ? rc : -EIO;
			}
			if (!mmproj_store->has_vision_weights()) {
				set_err(err, "mmproj '" + opts_.mmproj_path + "' contains no vision weights");
				shutdown();
				return -EINVAL;
			}
			vstore = mmproj_store.get();
		} else if (store_->has_vision_weights()) {
			vstore = store_.get();
		}

		if (vstore) {
			vision_cfg_ = VisionConfig{};
			rc = vstore->parse_vision_config(vision_cfg_, &verr);
			if (rc != 0) {
				set_err(err, "failed to parse vision config: " + verr);
				shutdown();
				return rc;
			}
			if (!vision_cfg_.valid()) {
				set_err(err, "invalid vision config (arch/dimensions)");
				shutdown();
				return -EINVAL;
			}
			if (vision_cfg_.out_hidden_size != cfg_.d_model) {
				set_err(err, "vision out_hidden_size (" + std::to_string(vision_cfg_.out_hidden_size) +
						     ") != text d_model (" + std::to_string(cfg_.d_model) + ")");
				shutdown();
				return -EINVAL;
			}

			VisionGpuChoice vchoice = opts_.vision_gpu;
			if (vchoice == VisionGpuChoice::Auto) {
				/* Metal-pinned default for every GPU mode (keeps R9700 VRAM free); Cpu when metal is unavailable. */
				if (opts_.mode == ExecMode::SingleCpu) {
					vchoice = VisionGpuChoice::Cpu;
				} else {
					vision_backend_ = create_metal_vision_backend();
					vchoice = vision_backend_ ? VisionGpuChoice::Metal : VisionGpuChoice::Cpu;
				}
			}
			if (!vision_backend_) {
				switch (vchoice) {
				case VisionGpuChoice::Metal: vision_backend_ = create_metal_vision_backend(); break;
				case VisionGpuChoice::Hip:   vision_backend_ = create_hip_vision_backend(); break;
				case VisionGpuChoice::Cpu:   vision_backend_ = create_cpu_vision_backend(); break;
				default: break;
				}
			}
			if (!vision_backend_) {
				set_err(err, std::string("vision backend '") + vision_gpu_name(vchoice) + "' is unavailable");
				shutdown();
				return -ENODEV;
			}
			rc = vision_backend_->load(*vstore, vision_cfg_, &verr);
			if (rc != 0) {
				set_err(err, "vision backend load failed: " + verr);
				shutdown();
				return rc;
			}

			/* Deterministic model fingerprint: vision weights content + every shape-affecting config field. */
			const Digest32 vfp = compute_store_fingerprint(*vstore, nullptr, nullptr);
			std::vector<uint8_t> fb;
			append_str(fb, "cinder:vision-fp:v2");
			fb.insert(fb.end(), vfp.begin(), vfp.end());
			uint32_t rope_theta_bits = 0u;
			std::memcpy(&rope_theta_bits, &vision_cfg_.rope_theta,
			            sizeof(rope_theta_bits));
			const uint32_t fields[] = {
				static_cast<uint32_t>(vision_cfg_.arch),
				vision_cfg_.depth,
				vision_cfg_.hidden_size,
				vision_cfg_.intermediate_size,
				vision_cfg_.out_hidden_size,
				vision_cfg_.num_heads,
				vision_cfg_.patch_size,
				vision_cfg_.temporal_patch_size,
				vision_cfg_.spatial_merge_size,
				vision_cfg_.num_position_embeddings,
				vision_cfg_.image_size,
				vision_cfg_.mm_tokens_per_image,
				vision_cfg_.pooling_kernel_size,
				vision_cfg_.default_output_length,
				vision_cfg_.max_tiles,
				static_cast<uint32_t>(vision_cfg_.projector_kind),
				static_cast<uint32_t>(vision_cfg_.act_kind),
				static_cast<uint32_t>(vision_cfg_.standardize ? 1u : 0u),
				static_cast<uint32_t>(vision_cfg_.use_clipped_linears ? 1u : 0u),
				rope_theta_bits,
				static_cast<uint32_t>(vision_cfg_.deepstack_visual_indexes.size()),
			};
			const auto *fbytes = reinterpret_cast<const uint8_t *>(fields);
			fb.insert(fb.end(), fbytes, fbytes + sizeof(fields));
			for (uint32_t di : vision_cfg_.deepstack_visual_indexes) {
				const auto *d = reinterpret_cast<const uint8_t *>(&di);
				fb.insert(fb.end(), d, d + sizeof(di));
			}
			const uint64_t px[2] = {vision_cfg_.min_pixels, vision_cfg_.max_pixels};
			const auto *pxb = reinterpret_cast<const uint8_t *>(px);
			fb.insert(fb.end(), pxb, pxb + sizeof(px));
			const Digest16 mfp = sha256_prefix16(fb.data(), fb.size());
			std::copy(mfp.begin(), mfp.end(), vision_model_fp_.begin());

			vision_embed_cache_ = std::make_unique<VisionEmbedCache>(opts_.vision_cache_mb * 1024u * 1024u);
		}
		/* mmproj_store (if any) is released here; the backend owns its materialized weights. */
	}

	/* Embedded Audio-in-VLM tower (Gemma 4 USM Conformer / Qwen2.5-Omni). */
	if (cfg_.has_audio_vlm() && opts_.vision_gpu != VisionGpuChoice::Disabled) {
		if (cfg_.audio_vlm.out_hidden_size != cfg_.d_model) {
			set_err(err, "audio_vlm out_hidden_size (" +
			                     std::to_string(cfg_.audio_vlm.out_hidden_size) +
			                     ") != text d_model (" + std::to_string(cfg_.d_model) +
			                     ")");
			shutdown();
			return -EINVAL;
		}
		VisionGpuChoice achoice = opts_.vision_gpu;
		if (achoice == VisionGpuChoice::Auto) {
			if (opts_.mode == ExecMode::SingleCpu)
				achoice = VisionGpuChoice::Cpu;
			else if (opts_.mode == ExecMode::SingleHip)
				achoice = VisionGpuChoice::Hip;
			else
				achoice = VisionGpuChoice::Metal;
		}
		std::string aerr;
		auto try_audio_choice = [&](VisionGpuChoice ch) -> int {
			std::unique_ptr<AudioVlmBackend> cand;
			switch (ch) {
			case VisionGpuChoice::Metal:
				cand = create_metal_audio_vlm_backend();
				break;
			case VisionGpuChoice::Hip:
				cand = create_hip_audio_vlm_backend();
				break;
			case VisionGpuChoice::Cpu:
				cand = create_cpu_audio_vlm_backend();
				break;
			default:
				return -ENODEV;
			}
			if (!cand)
				return -ENODEV;
			const int arc = cand->init(*store_, cfg_.audio_vlm, &aerr);
			if (arc != 0)
				return arc;
			audio_vlm_backend_ = std::move(cand);
			return 0;
		};
		int arc = try_audio_choice(achoice);
		if (arc != 0 && opts_.vision_gpu == VisionGpuChoice::Auto &&
		    achoice != VisionGpuChoice::Cpu) {
			aerr.clear();
			arc = try_audio_choice(VisionGpuChoice::Cpu);
		}
		if (arc != 0) {
			set_err(err, "audio_vlm backend init failed: " + aerr);
			shutdown();
			return arc;
		}
		audio_embed_cache_ =
			std::make_unique<AudioEmbedCache>(opts_.audio_vlm_cache_mb * 1024u * 1024u);
	}

	/* Load-time in-situ quantization (--weights auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4). */
	if (opts_.isq.active()) {
		if (opts_.isq.is_auto) {
			FitRequest freq;
			rc = build_engine_fit_request(opts_, *store_, cfg_, freq, err);
			if (rc != 0) {
				shutdown();
				return rc;
			}
			uint64_t extra_vision_bytes = 0u;
			if (!opts_.mmproj_path.empty() &&
			    opts_.vision_gpu != VisionGpuChoice::Disabled) {
				std::string merr;
				rc = inspect_mmproj_vision_bytes(opts_.mmproj_path,
				                                 extra_vision_bytes, &merr);
				if (rc != 0) {
					set_err(err, "failed to size mmproj '" + opts_.mmproj_path +
					                     "': " + merr);
					shutdown();
					return rc;
				}
			}
			bool hip_avail = false;
			uint64_t hip_total = 0u;
			uint64_t hip_free = 0u;
			if (fit_request_needs_hip(freq))
				hip_avail = probe_hip_device_vram(opts_.hip_lib_path, hip_total,
				                                  hip_free);
			HardwareProfile hw =
				detect_host_hardware_profile(hip_avail, hip_total, hip_free, 0u);
			if (fit_request_needs_cuda(freq)) {
				std::vector<ExternalGpuInfo> cuda_devs;
				if (probe_cuda_devices(cuda_devs, opts_.cuda_lib_path) == 0) {
					for (auto &d : cuda_devs)
						hw.external_gpus.push_back(std::move(d));
				}
			}
			enforce_single_egpu_gate(hw, freq.policy, /*allow_multi_egpu=*/false);
			IsqScheme resolved = IsqScheme::None;
			rc = resolve_auto_isq_scheme(*store_, cfg_, hw, freq, opts_.isq, resolved,
			                             nullptr, opts_.state_format,
			                             extra_vision_bytes);
			if (rc != 0) {
				set_err(err, "auto ISQ resolution failed");
				shutdown();
				return rc;
			}
			opts_.isq.is_auto = false;
			opts_.isq.scheme = resolved;
			if (resolved == IsqScheme::None) {
				std::fprintf(
					stderr,
					"[cinder] ISQ (auto): keeping native checkpoint weights\n");
			} else {
				std::fprintf(stderr, "[cinder] ISQ (auto): selected scheme '%s'\n",
				             isq_scheme_name(resolved));
			}
		}
		if (opts_.isq.scheme != IsqScheme::None) {
			store_ = wrap_model_store_isq(std::move(store_), opts_.isq);
			if (const auto *isq_store =
			            dynamic_cast<const IsqModelStore *>(store_.get())) {
				if (isq_store->quantized_tensor_count() > 0u) {
					constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
					std::fprintf(stderr,
					             "[cinder] ISQ (%s): %zu tensors (%.2f GiB -> "
					             "%.2f GiB, "
					             "saved %.2f GiB)\n",
					             isq_scheme_name(isq_store->scheme()),
					             isq_store->quantized_tensor_count(),
					             static_cast<double>(
							     isq_store->original_weight_bytes()) /
					                     kGiB,
					             static_cast<double>(
							     isq_store->quantized_weight_bytes()) /
					                     kGiB,
					             static_cast<double>(isq_store->saved_bytes()) /
					                     kGiB);
				} else {
					std::fprintf(stderr,
					             "[cinder] ISQ (%s): no eligible unquantized "
					             "tensors "
					             "(keeping checkpoint weights as-is)\n",
					             isq_scheme_name(isq_store->scheme()));
				}
			}
		}
	}

	/* Auto-load host/model calibration profile before auto-fit and backend sizing. */
	maybe_load_engine_calibration(*store_, cfg_, opts_);

	fit_reason_.clear();
	if (opts_.auto_mode || opts_.context_len == 0u) {
		ModelFootprint fp;
		inspect_model_footprint_store(*store_, cfg_, opts_.kv_type_k, opts_.kv_type_v, fp, opts_.state_format);
		if (!opts_.mmproj_path.empty() && opts_.vision_gpu != VisionGpuChoice::Disabled) {
			std::string merr;
			rc = apply_mmproj_footprint(opts_.mmproj_path, fp, &merr);
			if (rc != 0) {
				set_err(err, "failed to size mmproj '" + opts_.mmproj_path + "': " + merr);
				shutdown();
				return rc;
			}
		}
		FitRequest freq;
		rc = build_engine_fit_request(opts_, *store_, cfg_, freq, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		bool     hip_avail = false;
		uint64_t hip_total = 0u;
		uint64_t hip_free  = 0u;
		if (fit_request_needs_hip(freq))
			hip_avail = probe_hip_device_vram(opts_.hip_lib_path, hip_total, hip_free);
		HardwareProfile hw =
			detect_host_hardware_profile(hip_avail, hip_total, hip_free, 0u);
		if (fit_request_needs_cuda(freq)) {
			std::vector<ExternalGpuInfo> cuda_devs;
			if (probe_cuda_devices(cuda_devs, opts_.cuda_lib_path) == 0) {
				for (auto &d : cuda_devs)
					hw.external_gpus.push_back(std::move(d));
			}
		}
		enforce_single_egpu_gate(hw, freq.policy, /*allow_multi_egpu=*/false);
		const FitPlan plan = plan_model_fit(fp, hw, freq);
		if (opts_.auto_mode || plan.fits)
			fit_reason_ = plan.reason;
		if (opts_.auto_mode) {
			if (!plan.fits) {
				set_err(err, "auto-fit failed: " + plan.reason);
				shutdown();
				return -ENOMEM;
			}
			opts_.mode        = static_cast<ExecMode>(plan.chosen_mode);
			opts_.first_gpu   = static_cast<GpuChoice>(plan.first_gpu);
			opts_.second_gpu  = static_cast<GpuChoice>(plan.second_gpu);
			if (opts_.mode == ExecMode::PrefillDecode ||
			    opts_.mode == ExecMode::PrefillAccel) {
				opts_.prefill_gpu = static_cast<GpuChoice>(plan.first_gpu);
				opts_.decode_gpu = static_cast<GpuChoice>(plan.second_gpu);
				if (plan.resolved_pd_min_prompt_tokens > 0u &&
				    opts_.explicit_flags.cli_parsed &&
				    !opts_.explicit_flags.pd_min_prompt_tokens_set) {
					opts_.pd_min_prompt_tokens =
						plan.resolved_pd_min_prompt_tokens;
				}
			}
			if (opts_.split_layer == 0u && plan.split_layer > 0u)
				opts_.split_layer = plan.split_layer;
			if (opts_.expert_ratio == 0.0f && plan.expert_ratio > 0.0f)
				opts_.expert_ratio = plan.expert_ratio;
			if (plan.moe_cache_enabled && opts_.moe_cache_slots == 0u &&
			    plan.moe_cache_slots > 0u)
				opts_.moe_cache_slots = plan.moe_cache_slots;
			if (opts_.context_len == 0u)
				opts_.context_len = plan.resolved_context_len;
			std::fprintf(stderr, "[cinder] auto-fit: %s\n", plan.reason.c_str());
		} else if (opts_.context_len == 0u) {
			/* --context-len auto: never fall back to the checkpoint's full context when sizing fails. */
			if (!plan.fits || plan.resolved_context_len == 0u) {
				set_err(err, "auto context sizing failed (pass an explicit --context-len): " + plan.reason);
				shutdown();
				return -ENOMEM;
			}
			if (plan.moe_cache_enabled && opts_.moe_cache_slots == 0u &&
			    plan.moe_cache_slots > 0u)
				opts_.moe_cache_slots = plan.moe_cache_slots;
			opts_.context_len = plan.resolved_context_len;
		}
	}

	if (opts_.context_len == 0u)
		opts_.context_len = cfg_.max_seq_len > 0u ? cfg_.max_seq_len : 2048u;
	else if (cfg_.max_seq_len > 0u && opts_.context_len > cfg_.max_seq_len)
		opts_.context_len = cfg_.max_seq_len;

	effective_slots_     = effective_batch_slots(opts_);
	opts_.max_batch_size = effective_slots_;

	/*
	 * Inkling 2 supports single-backend modes plus visit-aware LayerSplit and
	 * ExpertSplit; Speculative and PrefillDecode remain unsupported.
	 */
	const bool inkling2_topology_ok = opts_.mode == ExecMode::SingleCpu ||
					  opts_.mode == ExecMode::SingleMetal ||
					  opts_.mode == ExecMode::SingleHip ||
					  opts_.mode == ExecMode::SingleCuda ||
					  opts_.mode == ExecMode::LayerSplit ||
					  opts_.mode == ExecMode::ExpertSplit;
	if (cfg_.is_inkling2() && !inkling2_topology_ok) {
		set_err(err, std::string("inkling2_loop supports only single-cpu, single-metal, single-hip, "
					 "single-cuda, layer-split and expert-split (requested ") +
				     exec_mode_name(opts_.mode) + ")");
		shutdown();
		return -ENOTSUP;
	}
	const bool bidir_topology_ok =
		opts_.mode == ExecMode::SingleCpu || opts_.mode == ExecMode::SingleMetal ||
		opts_.mode == ExecMode::SingleHip || opts_.mode == ExecMode::SingleCuda;
	if (cfg_.is_bidirectional() && !bidir_topology_ok) {
		set_err(err, std::string("bidirectional encoder models support only single-cpu, "
		                         "single-metal, "
		                         "single-hip and single-cuda (requested ") +
		                     exec_mode_name(opts_.mode) + ")");
		shutdown();
		return -ENOTSUP;
	}

	/*
	 * An auto prefill chunk is sized once the backend that runs prefill exists (its memory is then known) and
	 * clamped once the model is loaded (the backend then reports what its grouped-MoE scratch serves).
	 */
	const bool auto_chunk = !opts_.prefill_chunk_explicit && opts_.prefill_chunk == kDefaultPrefillChunk &&
				auto_prefill_chunk_device(opts_) != AutoChunkDevice::None;

	switch (opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::SingleCuda: {
		GpuChoice choice = GpuChoice::Cpu;
		if (opts_.mode == ExecMode::SingleMetal)
			choice = GpuChoice::Metal;
		else if (opts_.mode == ExecMode::SingleHip)
			choice = GpuChoice::Hip;
		else if (opts_.mode == ExecMode::SingleCuda)
			choice = GpuChoice::Cuda;

		primary_ = make_backend(choice, err);
		if (!primary_) {
			shutdown();
			return -EIO;
		}
		if (choice == GpuChoice::Cuda) {
			opts_.cuda_vram_budget_gb = resolve_auto_cuda_budget_gb(
				opts_.cuda_vram_budget_gb,
				discrete_total_vram_bytes(choice, primary_.get()));
		} else {
			resolve_auto_hip_budget(opts_, hip_total_vram_bytes(choice, primary_.get()));
		}
		const bool discrete_owns = (choice == GpuChoice::Hip || choice == GpuChoice::Cuda);
		const uint32_t cache_slots =
			(choice == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_, 0u,
		                                                    cfg_.n_layers, cfg_.n_experts);
		const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			resolve_auto_kv_pool_tokens(*store_, cfg_, opts_, opts_.context_len,
		                                    effective_slots_, discrete_owns, 0u,
		                                    cfg_.n_layers, true, true, 0u, 0u, cache_slots),
			choice == GpuChoice::Metal ? primary_->max_buffer_length() : 0u);
		if (auto_chunk) {
			opts_.prefill_chunk = resolve_auto_prefill_chunk(
				auto_prefill_chunk_device(opts_), *store_, cfg_, opts_,
				effective_slots_, pool_tokens,
				metal_budget_bytes_for(opts_, choice, primary_.get()),
				/*other_resident_bytes=*/0u, 0u, true, cache_slots);
		}
		rc = check_metal_working_set_preflight(
			choice == GpuChoice::Metal
				? estimate_metal_side_bytes(
					  opts_, full_model_side(*store_, cfg_, effective_slots_,
		                                                 0u, pool_tokens, cache_slots))
				: 0u,
			metal_budget_bytes_for(opts_, choice, primary_.get()), opts_.mode,
			opts_.split_layer, opts_.expert_ratio, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		const ExpertSlice single_slice = make_moe_cache_slice(
			0u, 0xFFFFFFFFu, false, false, cache_slots, opts_.moe_cold_tier);
		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true,
		                          single_slice);
		if (rc != 0) {
			set_err(err, "primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		if (auto_chunk) {
			opts_.prefill_chunk =
				clamp_auto_prefill_chunk(opts_.prefill_chunk, primary_->max_grouped_moe_prefill_tokens());
		}
		const uint32_t pchunk =
			(opts_.prefill_chunk > 0u) ? opts_.prefill_chunk : kDefaultPrefillChunk;
		const KvPoolConfig kv_cfg = build_paged_kv_config(
			opts_, cfg_, opts_.context_len, effective_slots_, pool_tokens, pchunk,
			/*allow_grow=*/true);
		rc = primary_->alloc_state_paged(kv_cfg);
		if (rc != 0) {
			set_err(err, "primary alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::LayerSplit: {
		if (cfg_.n_layers < 2u) {
			set_err(err, "layer-split requires at least 2 layers");
			shutdown();
			return -EINVAL;
		}
		if (opts_.split_layer >= cfg_.n_layers) {
			set_err(err, "split_layer must be < n_layers");
			shutdown();
			return -EINVAL;
		}
		/* The HIP backend is created first: the auto VRAM budget behind the split comes from its reported VRAM. */
		if (!(primary_ = make_backend(opts_.first_gpu, err)) ||
		    !(secondary_ = make_backend(opts_.second_gpu, err))) {
			shutdown();
			return -EIO;
		}
		resolve_auto_hip_budget(opts_, std::max(hip_total_vram_bytes(opts_.first_gpu, primary_.get()),
							hip_total_vram_bytes(opts_.second_gpu, secondary_.get())));

		resolved_split_layer_ = resolve_split_layer(*store_, cfg_, opts_);
		if (cfg_.has_kv_sharing()) {
			const uint32_t first_prod = cfg_.first_kv_producer_layer();
			if (resolved_split_layer_ == 0u || resolved_split_layer_ > first_prod) {
				set_err(err, "layer-split split_layer (" +
				                     std::to_string(resolved_split_layer_) +
				                     ") crosses KV-sharing producer boundary (must "
				                     "be <= " +
				                     std::to_string(first_prod) + ")");
				shutdown();
				return -EINVAL;
			}
		}
		inkling2_segments_.clear();
		if (cfg_.is_inkling2()) {
			rc = inkling2_plan_layer_split_segments(cfg_, resolved_split_layer_, inkling2_segments_);
			if (rc != 0 || inkling2_segments_.empty()) {
				set_err(err, "inkling2_plan_layer_split_segments failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc != 0 ? rc : -EINVAL;
			}
		}
		const bool head_on_primary = cfg_.is_inkling2() && !inkling2_segments_.empty() &&
					     inkling2_segments_.back().owner_gpu == 0u;

		const bool hip_first  = (opts_.first_gpu == GpuChoice::Hip);
		const bool hip_second = (opts_.second_gpu == GpuChoice::Hip);
		const bool hip_owns   = hip_first || hip_second;
		const uint32_t hip_l0 = hip_first ? 0u : resolved_split_layer_;
		const uint32_t hip_l1 = hip_second ? cfg_.n_layers : resolved_split_layer_;
		const uint64_t metal_buffer_limit = tighter_limit(
			opts_.first_gpu == GpuChoice::Metal ? primary_->max_buffer_length() : 0u,
			opts_.second_gpu == GpuChoice::Metal ? secondary_->max_buffer_length() : 0u);
		const uint32_t pri_cache_slots =
			(opts_.first_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_, 0u,
		                                                    resolved_split_layer_,
		                                                    cfg_.n_experts);
		const uint32_t sec_cache_slots =
			(opts_.second_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_,
		                                                    resolved_split_layer_,
		                                                    cfg_.n_layers, cfg_.n_experts);
		const uint32_t hip_cache_slots =
			hip_first ? pri_cache_slots : (hip_second ? sec_cache_slots : 0u);
		const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			resolve_auto_kv_pool_tokens(*store_, cfg_, opts_, opts_.context_len,
		                                    effective_slots_, hip_owns, hip_l0, hip_l1,
		                                    hip_first, hip_second, 0u, 0u, hip_cache_slots),
			metal_buffer_limit);

		MetalSideSpec primary_side = full_model_side(*store_, cfg_, effective_slots_, 0u,
		                                             pool_tokens, pri_cache_slots);
		primary_side.layer_end = resolved_split_layer_;
		primary_side.has_head  = head_on_primary;
		MetalSideSpec secondary_side = primary_side;
		secondary_side.layer_start = resolved_split_layer_;
		secondary_side.layer_end = cfg_.n_layers;
		secondary_side.has_embed = false;
		secondary_side.has_head = !head_on_primary;
		secondary_side.moe_cache_slots = sec_cache_slots;
		uint64_t metal_estimate = 0u;
		uint64_t metal_budget   = 0u;
		if (opts_.first_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(opts_, primary_side);
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.first_gpu, primary_.get()));
		}
		if (opts_.second_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(opts_, secondary_side);
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.second_gpu, secondary_.get()));
		}
		rc = check_metal_working_set_preflight(metal_estimate, metal_budget, opts_.mode,
						       resolved_split_layer_, opts_.expert_ratio, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}

		const ExpertSlice ls_pri_slice = make_moe_cache_slice(
			0u, 0xFFFFFFFFu, false, false, pri_cache_slots, opts_.moe_cold_tier);
		const ExpertSlice ls_sec_slice = make_moe_cache_slice(
			0u, 0xFFFFFFFFu, false, false, sec_cache_slots, opts_.moe_cold_tier);
		rc = primary_->load_model(*store_, cfg_, 0u, resolved_split_layer_, true,
		                          head_on_primary, ls_pri_slice);
		if (rc != 0) {
			set_err(err, "layer-split primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(*store_, cfg_, resolved_split_layer_, cfg_.n_layers,
		                            false, !head_on_primary, ls_sec_slice);
		if (rc != 0) {
			set_err(err, "layer-split secondary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pchunk =
			(opts_.prefill_chunk > 0u) ? opts_.prefill_chunk : kDefaultPrefillChunk;
		const KvPoolConfig kv_cfg = build_paged_kv_config(
			opts_, cfg_, opts_.context_len, effective_slots_, pool_tokens, pchunk,
			/*allow_grow=*/true);
		rc = primary_->alloc_state_paged(kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state_paged(kv_cfg);
		if (rc != 0) {
			set_err(err, "layer-split alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		/* Keep LayerSplit 4-slot arena inside a single 64 MiB Cinder DART slab. */
		constexpr size_t kMaxLayerSplitSlot = 16u * 1024u * 1024u;
		size_t raw_slot = 0u;
		if (cfg_.is_inkling2()) {
			const size_t one_tok = inkling2_boundary_state_bytes(cfg_, 1u, opts_.wire_f32);
			if (one_tok <= sizeof(Inkling2BoundaryHeader)) {
				set_err(err, "invalid inkling2 boundary state sizing");
				shutdown();
				return -EINVAL;
			}
			const size_t per_tok_payload = one_tok - sizeof(Inkling2BoundaryHeader);
			if (per_tok_payload > 0u && kMaxLayerSplitSlot > sizeof(Inkling2BoundaryHeader)) {
				const uint32_t max_chunk = std::max<uint32_t>(
					1u, static_cast<uint32_t>((kMaxLayerSplitSlot - sizeof(Inkling2BoundaryHeader)) /
								  per_tok_payload));
				if (opts_.prefill_chunk > max_chunk)
					opts_.prefill_chunk = max_chunk;
			}
			const uint32_t max_toks = static_cast<uint32_t>(
				std::max<size_t>(opts_.prefill_chunk, effective_slots_));
			raw_slot = inkling2_boundary_state_bytes(cfg_, max_toks, opts_.wire_f32);
			if (raw_slot == 0u) {
				set_err(err, "inkling2 boundary state size overflow");
				shutdown();
				return -EINVAL;
			}
		} else {
			const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
			const size_t per_tok_bytes = static_cast<size_t>(cfg_.residual_dim()) * elem_bytes;
			if (per_tok_bytes > 0u) {
				const uint32_t max_chunk = std::max<uint32_t>(
					1u, static_cast<uint32_t>(kMaxLayerSplitSlot / per_tok_bytes));
				if (opts_.prefill_chunk > max_chunk)
					opts_.prefill_chunk = max_chunk;
			}
			const size_t max_toks = std::max<size_t>(opts_.prefill_chunk, effective_slots_);
			raw_slot = max_toks * per_tok_bytes;
		}
		const size_t slot_stride = align_up(std::max<size_t>(raw_slot, MACRDNA_METAL_PAGE_SIZE),
						    MACRDNA_METAL_PAGE_SIZE);
		const uint32_t slot_count = 4u;
		rc = alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::ExpertSplit: {
		if (!cfg_.is_moe() || cfg_.n_experts < 2u) {
			set_err(err, "expert-split requires a MoE model with at least 2 experts");
			shutdown();
			return -EINVAL;
		}

		/* The HIP backend is created first: the auto VRAM budget behind the expert ratio comes from its reported VRAM. */
		if (!(primary_ = make_backend(opts_.first_gpu, err)) ||
		    !(secondary_ = make_backend(opts_.second_gpu, err))) {
			shutdown();
			return -EIO;
		}
		resolve_auto_hip_budget(opts_, std::max(hip_total_vram_bytes(opts_.first_gpu, primary_.get()),
							hip_total_vram_bytes(opts_.second_gpu, secondary_.get())));
		resolved_hip_experts_ = resolve_hip_experts(*store_, cfg_, opts_);

		const uint32_t pri_local_exps = (cfg_.n_experts > resolved_hip_experts_)
		                                        ? (cfg_.n_experts - resolved_hip_experts_)
		                                        : 0u;
		const uint32_t pri_cache_slots =
			(opts_.first_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_, 0u,
		                                                    cfg_.n_layers, pri_local_exps);
		const uint32_t sec_cache_slots =
			(opts_.second_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_, 0u,
		                                                    cfg_.n_layers,
		                                                    resolved_hip_experts_);
		const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			resolve_auto_kv_pool_tokens(
				*store_, cfg_, opts_, opts_.context_len, effective_slots_,
				opts_.first_gpu == GpuChoice::Hip, 0u, cfg_.n_layers, true, true,
				resolved_hip_experts_, 0u, pri_cache_slots),
			opts_.first_gpu == GpuChoice::Metal ? primary_->max_buffer_length() : 0u);

		MetalSideSpec trunk_side = full_model_side(*store_, cfg_, effective_slots_, 0u,
		                                           pool_tokens, pri_cache_slots);
		trunk_side.exp_start = resolved_hip_experts_;
		trunk_side.exp_end   = cfg_.n_experts;
		MetalSideSpec worker_side =
			full_model_side(*store_, cfg_, 1u, 0u, 0u, sec_cache_slots);
		worker_side.has_embed    = false;
		worker_side.has_head     = false;
		worker_side.experts_only = true;
		worker_side.exp_end      = resolved_hip_experts_;
		uint64_t metal_estimate = 0u;
		uint64_t metal_budget   = 0u;
		if (opts_.first_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(opts_, trunk_side);
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.first_gpu, primary_.get()));
		}
		if (opts_.second_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(opts_, worker_side);
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.second_gpu, secondary_.get()));
		}
		rc = check_metal_working_set_preflight(
			metal_estimate, metal_budget, opts_.mode, opts_.split_layer,
			static_cast<float>(resolved_hip_experts_) / static_cast<float>(cfg_.n_experts), err);
		if (rc != 0) {
			shutdown();
			return rc;
		}

		ExpertSlice primary_slice =
			make_moe_cache_slice(resolved_hip_experts_, cfg_.n_experts, false, false,
		                             pri_cache_slots, opts_.moe_cold_tier);
		ExpertSlice worker_slice =
			make_moe_cache_slice(0u, resolved_hip_experts_, true, false,
		                             sec_cache_slots, opts_.moe_cold_tier);

		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true, primary_slice);
		if (rc != 0) {
			set_err(err, "expert-split primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, false, false, worker_slice);
		if (rc != 0) {
			set_err(err, "expert-split worker load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pchunk =
			(opts_.prefill_chunk > 0u) ? opts_.prefill_chunk : kDefaultPrefillChunk;
		const KvPoolConfig kv_cfg = build_paged_kv_config(
			opts_, cfg_, opts_.context_len, effective_slots_, pool_tokens, pchunk,
			/*allow_grow=*/true);
		rc = primary_->alloc_state_paged(kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state(opts_.context_len);
		if (rc != 0) {
			set_err(err, "expert-split alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		/* Keep ExpertSplit shared slab inside a single 64 MiB Cinder DART slab. */
		constexpr size_t kMaxDartSlab = 64u * 1024u * 1024u;
		const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t per_tok_bytes =
			2u * static_cast<size_t>(cfg_.d_model) * elem_bytes +
			static_cast<size_t>(cfg_.n_experts_used) * (sizeof(int32_t) + sizeof(float));
		const size_t slab_overhead = sizeof(MoeRouteHeader) + 2u * 64u + MACRDNA_METAL_PAGE_SIZE;
		if (per_tok_bytes > 0u && kMaxDartSlab > slab_overhead) {
			const uint32_t max_chunk = std::max<uint32_t>(
				1u, static_cast<uint32_t>((kMaxDartSlab - slab_overhead) / per_tok_bytes));
			if (opts_.prefill_chunk > max_chunk)
				opts_.prefill_chunk = max_chunk;
		}
		const size_t max_n = std::max<size_t>({1u, opts_.prefill_chunk, effective_slots_});
		const size_t in_bytes = max_n * cfg_.d_model * elem_bytes;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   max_n * cfg_.n_experts_used * (sizeof(int32_t) + sizeof(float));
		const size_t out_bytes = in_bytes;

		expert_in_offset_    = 0u;
		expert_route_offset_ = align_up(in_bytes, 64u);
		expert_out_offset_   = align_up(expert_route_offset_ + route_bytes, 64u);
		const size_t slab_bytes = align_up(expert_out_offset_ + out_bytes, MACRDNA_METAL_PAGE_SIZE);

		rc = alloc_shared_arena(slab_bytes, 1u, slab_bytes, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::Speculative: {
		if (opts_.draft_mode == DraftMode::Ngram) {
			/* Standalone zero-weight prompt-copy n-gram drafter on the target device. */
			same_gpu_spec_ = true;
			opts_.draft_gpu = opts_.target_gpu;
			if (!opts_.draft_tokens_explicit)
				opts_.draft_tokens = 8u;

			primary_ = make_backend(opts_.target_gpu, err);
			if (!primary_) {
				shutdown();
				return -EIO;
			}
			if (opts_.target_gpu == GpuChoice::Cuda) {
				opts_.cuda_vram_budget_gb = resolve_auto_cuda_budget_gb(
					opts_.cuda_vram_budget_gb,
					discrete_total_vram_bytes(opts_.target_gpu, primary_.get()));
			} else {
				resolve_auto_hip_budget(opts_, hip_total_vram_bytes(opts_.target_gpu, primary_.get()));
			}
			const bool target_discrete =
				(opts_.target_gpu == GpuChoice::Hip || opts_.target_gpu == GpuChoice::Cuda);
			const uint32_t target_cache_slots =
				(opts_.target_gpu == GpuChoice::Cpu)
					? 0u
					: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_,
			                                                    0u, cfg_.n_layers,
			                                                    cfg_.n_experts);
			const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
				cfg_, opts_,
				resolve_auto_kv_pool_tokens(*store_, cfg_, opts_, opts_.context_len,
			                                    effective_slots_, target_discrete, 0u,
			                                    cfg_.n_layers, true, true, 0u, 0u,
			                                    target_cache_slots),
				opts_.target_gpu == GpuChoice::Metal ? primary_->max_buffer_length()
								     : 0u);
			if (opts_.target_gpu == GpuChoice::Metal) {
				const uint64_t metal_estimate = estimate_metal_side_bytes(
					opts_, full_model_side(*store_, cfg_, effective_slots_,
				                               spec_max_verify_rows(opts_),
				                               pool_tokens, target_cache_slots));
				const uint64_t metal_budget =
					metal_budget_bytes_for(opts_, opts_.target_gpu, primary_.get());
				rc = check_metal_working_set_preflight(metal_estimate, metal_budget, opts_.mode,
								       opts_.split_layer, opts_.expert_ratio, err);
				if (rc != 0) {
					shutdown();
					return rc;
				}
			}

			const ExpertSlice ng_slice =
				make_moe_cache_slice(0u, 0xFFFFFFFFu, false, false,
			                             target_cache_slots, opts_.moe_cold_tier);
			rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true,
			                          ng_slice);
			if (rc != 0) {
				set_err(err, "speculative ngram target load_model failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			const uint32_t pchunk = (opts_.prefill_chunk > 0u) ? opts_.prefill_chunk
			                                                   : kDefaultPrefillChunk;
			const KvPoolConfig ng_kv_cfg = build_paged_kv_config(
				opts_, cfg_, opts_.context_len, effective_slots_, pool_tokens,
				std::max(pchunk, spec_max_verify_rows(opts_)), /*allow_grow=*/true);
			rc = primary_->alloc_state_paged(ng_kv_cfg);
			if (rc != 0) {
				set_err(err, "speculative ngram alloc_state_paged failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			break;
		}
		if (opts_.draft_mode == DraftMode::DFlash2) {
			if (opts_.dflash2_model_path.empty()) {
				set_err(err, "--draft-mode dflash2 requires --dflash2-model <checkpoint dir>");
				shutdown();
				return -EINVAL;
			}
			/* The drafter taps the target's own layers and drafts on the same device. */
			if (opts_.draft_gpu != opts_.target_gpu) {
				set_err(err, "--draft-mode dflash2 runs the drafter on the target GPU: --draft-gpu must equal "
					     "--target-gpu");
				shutdown();
				return -ENOTSUP;
			}
			DFlash2Config d2_cfg;
			std::string   d2_err;
			rc = parse_dflash2_config(opts_.dflash2_model_path, d2_cfg, &d2_err);
			if (rc != 0) {
				set_err(err, "DFlash2 checkpoint '" + opts_.dflash2_model_path + "': " + d2_err);
				shutdown();
				return rc;
			}
			dflash2_tap_layers_ = d2_cfg.target_layer_ids;
			same_gpu_spec_      = true;
			/* Without an explicit --draft-tokens a round drafts the whole block (block_size - 1 rows). */
			if (!opts_.draft_tokens_explicit && d2_cfg.block_size > 1u)
				opts_.draft_tokens = d2_cfg.block_size - 1u;

			primary_ = make_backend(opts_.target_gpu, err);
			if (!primary_) {
				shutdown();
				return -EIO;
			}
			resolve_auto_hip_budget(opts_, hip_total_vram_bytes(opts_.target_gpu, primary_.get()));
			const uint64_t d2_bytes =
				(opts_.target_gpu == GpuChoice::Hip ||
			         opts_.target_gpu == GpuChoice::Metal)
					? estimate_dflash2_drafter_bytes(d2_cfg, cfg_, opts_,
			                                                 opts_.dflash2_model_path)
					: 0u;
			const uint64_t d2_hip_bytes =
				(opts_.target_gpu == GpuChoice::Hip) ? d2_bytes : 0u;
			const uint32_t d2_cache_slots =
				(opts_.target_gpu == GpuChoice::Cpu)
					? 0u
					: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_,
			                                                    0u, cfg_.n_layers,
			                                                    cfg_.n_experts);
			const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
				cfg_, opts_,
				resolve_auto_kv_pool_tokens(
					*store_, cfg_, opts_, opts_.context_len, effective_slots_,
					opts_.target_gpu == GpuChoice::Hip, 0u, cfg_.n_layers, true,
					true, 0u, d2_hip_bytes, d2_cache_slots),
				opts_.target_gpu == GpuChoice::Metal ? primary_->max_buffer_length()
								     : 0u);
			if (opts_.target_gpu == GpuChoice::Metal) {
				const uint64_t metal_estimate =
					estimate_metal_side_bytes(
						opts_,
						full_model_side(*store_, cfg_, effective_slots_,
				                                spec_max_verify_rows(opts_),
				                                pool_tokens, d2_cache_slots)) +
					d2_bytes;
				const uint64_t metal_budget = metal_budget_bytes_for(
					opts_, opts_.target_gpu, primary_.get());
				rc = check_metal_working_set_preflight(
					metal_estimate, metal_budget, opts_.mode, opts_.split_layer,
					opts_.expert_ratio, err);
				if (rc != 0) {
					shutdown();
					return rc;
				}
			}

			const ExpertSlice d2_slice = make_moe_cache_slice(
				0u, 0xFFFFFFFFu, false, false, d2_cache_slots, opts_.moe_cold_tier);
			rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true,
			                          d2_slice);
			if (rc != 0) {
				set_err(err, "speculative DFlash2 target load_model failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			const uint32_t pchunk = (opts_.prefill_chunk > 0u) ? opts_.prefill_chunk
			                                                   : kDefaultPrefillChunk;
			const KvPoolConfig d2_kv_cfg =
				build_paged_kv_config(opts_, cfg_, opts_.context_len,
			                              effective_slots_, pool_tokens, pchunk,
			                              /*allow_grow=*/true);
			rc = primary_->alloc_state_paged(d2_kv_cfg);
			if (rc != 0) {
				set_err(err, "speculative DFlash2 alloc_state_paged failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			rc = primary_->load_dflash2_drafter(opts_.dflash2_model_path, &d2_err);
			if (rc != 0) {
				set_err(err, !d2_err.empty() ? d2_err
							     : "DFlash2 drafter load failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			/* Tap capture stays off until a solo request arms it: batched decode never pays for taps. */
			rc = primary_->set_hidden_tap_layers({});
			if (rc != 0) {
				set_err(err, "DFlash2 tap capture reset failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			break;
		}
		if (opts_.draft_mode == DraftMode::Eagle3) {
			if (opts_.eagle3_model_path.empty()) {
				set_err(err, "--draft-mode eagle3 requires --eagle3-model "
				             "<checkpoint dir>");
				shutdown();
				return -EINVAL;
			}
			/* The drafter taps the target's own layers and drafts on the same device. */
			if (opts_.draft_gpu != opts_.target_gpu) {
				set_err(err, "--draft-mode eagle3 runs the drafter on the target "
				             "GPU: --draft-gpu must "
				             "equal --target-gpu");
				shutdown();
				return -ENOTSUP;
			}
			Eagle3Config e3_cfg;
			std::string e3_err;
			rc = parse_eagle3_config(opts_.eagle3_model_path, e3_cfg, &e3_err);
			if (rc != 0) {
				set_err(err, "EAGLE-3 checkpoint '" + opts_.eagle3_model_path +
				                     "': " + e3_err);
				shutdown();
				return rc;
			}
			eagle3_tap_layers_ = resolve_eagle3_tap_layers(e3_cfg, cfg_.n_layers);
			same_gpu_spec_ = true;

			primary_ = make_backend(opts_.target_gpu, err);
			if (!primary_) {
				shutdown();
				return -EIO;
			}
			if (opts_.target_gpu == GpuChoice::Cuda) {
				opts_.cuda_vram_budget_gb = resolve_auto_cuda_budget_gb(
					opts_.cuda_vram_budget_gb,
					discrete_total_vram_bytes(opts_.target_gpu,
				                                  primary_.get()));
			} else {
				resolve_auto_hip_budget(
					opts_,
					hip_total_vram_bytes(opts_.target_gpu, primary_.get()));
			}
			const bool target_discrete = (opts_.target_gpu == GpuChoice::Hip ||
			                              opts_.target_gpu == GpuChoice::Cuda);
			const uint64_t e3_bytes =
				(target_discrete || opts_.target_gpu == GpuChoice::Metal)
					? estimate_eagle3_drafter_bytes(e3_cfg, cfg_, opts_,
			                                                opts_.eagle3_model_path)
					: 0u;
			const uint64_t e3_discrete_bytes = target_discrete ? e3_bytes : 0u;
			const uint32_t e3_cache_slots =
				(opts_.target_gpu == GpuChoice::Cpu)
					? 0u
					: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_,
			                                                    0u, cfg_.n_layers,
			                                                    cfg_.n_experts);
			const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
				cfg_, opts_,
				resolve_auto_kv_pool_tokens(*store_, cfg_, opts_, opts_.context_len,
			                                    effective_slots_, target_discrete, 0u,
			                                    cfg_.n_layers, true, true, 0u,
			                                    e3_discrete_bytes, e3_cache_slots),
				opts_.target_gpu == GpuChoice::Metal ? primary_->max_buffer_length()
								     : 0u);
			if (opts_.target_gpu == GpuChoice::Metal) {
				const uint64_t metal_estimate =
					estimate_metal_side_bytes(
						opts_,
						full_model_side(*store_, cfg_, effective_slots_,
				                                spec_max_verify_rows(opts_),
				                                pool_tokens, e3_cache_slots)) +
					e3_bytes;
				const uint64_t metal_budget = metal_budget_bytes_for(
					opts_, opts_.target_gpu, primary_.get());
				rc = check_metal_working_set_preflight(
					metal_estimate, metal_budget, opts_.mode, opts_.split_layer,
					opts_.expert_ratio, err);
				if (rc != 0) {
					shutdown();
					return rc;
				}
			}

			const ExpertSlice e3_slice = make_moe_cache_slice(
				0u, 0xFFFFFFFFu, false, false, e3_cache_slots, opts_.moe_cold_tier);
			rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true,
			                          e3_slice);
			if (rc != 0) {
				set_err(err, "speculative EAGLE-3 target load_model failed (" +
				                     std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			const uint32_t pchunk = (opts_.prefill_chunk > 0u) ? opts_.prefill_chunk
			                                                   : kDefaultPrefillChunk;
			const KvPoolConfig e3_kv_cfg = build_paged_kv_config(
				opts_, cfg_, opts_.context_len, effective_slots_, pool_tokens,
				std::max(pchunk, spec_max_verify_rows(opts_)), /*allow_grow=*/true);
			rc = primary_->alloc_state_paged(e3_kv_cfg);
			if (rc != 0) {
				set_err(err, "speculative EAGLE-3 alloc_state_paged failed (" +
				                     std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			rc = primary_->load_eagle3_drafter(opts_.eagle3_model_path, &e3_err);
			if (rc != 0) {
				set_err(err, !e3_err.empty() ? e3_err
				                             : "EAGLE-3 drafter load failed (" +
				                                       std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			/* Tap capture stays off until a solo request arms it: batched decode never pays for taps. */
			rc = primary_->set_hidden_tap_layers({});
			if (rc != 0) {
				set_err(err, "EAGLE-3 tap capture reset failed (" +
				                     std::to_string(rc) + ")");
				shutdown();
				return rc;
			}
			break;
		}
		if (opts_.draft_mode == DraftMode::Mtp) {
			const ModelStore *mtp_store = store_.get();
			if (!opts_.mtp_model_path.empty()) {
				rc = open_model_store(opts_.mtp_model_path, draft_store_, err);
				if (rc != 0 || !draft_store_) {
					shutdown();
					return rc != 0 ? rc : -EIO;
				}
				rc = draft_store_->parse_model_config(draft_cfg_, err);
				if (rc != 0) {
					shutdown();
					return rc;
				}
				if (draft_cfg_.vocab_size != 0u && draft_cfg_.vocab_size != cfg_.vocab_size) {
					set_err(err, "MTP and target models must share the same vocab_size");
					shutdown();
					return -EINVAL;
				}
				if (draft_cfg_.d_model != cfg_.d_model ||
				    draft_cfg_.mtp_hidden_dim() != cfg_.mtp_hidden_dim()) {
					set_err(err, "MTP and target models must share the same d_model and MTP hidden width");
					shutdown();
					return -EINVAL;
				}
				mtp_store = draft_store_.get();
			} else {
				draft_cfg_ = cfg_;
			}

			if (!store_has_mtp_block(*mtp_store, draft_cfg_)) {
				set_err(err, "speculative --draft-mode mtp requires a checkpoint with nextn MTP tensors");
				shutdown();
				return -EINVAL;
			}

			/*
			 * draft_gpu == target_gpu with the MTP block embedded in the target checkpoint: one backend runs the
			 * trunk and the MTP block and shares the target's embedding, head and scratch; secondary_ stays null.
			 */
			same_gpu_spec_ = opts_.mtp_model_path.empty() && opts_.draft_gpu == opts_.target_gpu;
			primary_       = make_backend(opts_.target_gpu, err);
			if (primary_ && !same_gpu_spec_)
				secondary_ = make_backend(opts_.draft_gpu, err);
			if (!primary_ || (!same_gpu_spec_ && !secondary_)) {
				shutdown();
				return -EIO;
			}
			resolve_auto_hip_budget(opts_, std::max(hip_total_vram_bytes(opts_.target_gpu, primary_.get()),
								hip_total_vram_bytes(opts_.draft_gpu, draft_backend())));

			const uint32_t mtp_cache_slots =
				(opts_.target_gpu == GpuChoice::Cpu)
					? 0u
					: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_,
			                                                    0u, cfg_.n_layers,
			                                                    cfg_.n_experts);
			const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
				cfg_, opts_,
				resolve_auto_kv_pool_tokens(
					*store_, cfg_, opts_, opts_.context_len, effective_slots_,
					opts_.target_gpu == GpuChoice::Hip, 0u, cfg_.n_layers, true,
					true, 0u, 0u, mtp_cache_slots),
				opts_.target_gpu == GpuChoice::Metal ? primary_->max_buffer_length()
								     : 0u);
			uint64_t metal_estimate = 0u;
			uint64_t metal_budget   = 0u;
			if (opts_.target_gpu == GpuChoice::Metal) {
				metal_estimate += estimate_metal_side_bytes(
					opts_, full_model_side(*store_, cfg_, effective_slots_,
				                               spec_max_verify_rows(opts_),
				                               pool_tokens, mtp_cache_slots));
				metal_budget = std::max(
					metal_budget, metal_budget_bytes_for(opts_, opts_.target_gpu, primary_.get()));
			}
			if (opts_.draft_gpu == GpuChoice::Metal) {
				metal_estimate += estimate_mtp_metal_side_bytes(*mtp_store, draft_cfg_, opts_,
										/*standalone=*/!same_gpu_spec_);
				metal_budget = std::max(
					metal_budget, metal_budget_bytes_for(opts_, opts_.draft_gpu, draft_backend()));
			}
			rc = check_metal_working_set_preflight(metal_estimate, metal_budget, opts_.mode,
							       opts_.split_layer, opts_.expert_ratio, err);
			if (rc != 0) {
				shutdown();
				return rc;
			}

			ExpertSlice mtp_slice{};
			mtp_slice.load_mtp = true;
			if (same_gpu_spec_) {
				ExpertSlice target_mtp_slice =
					make_moe_cache_slice(0u, 0xFFFFFFFFu, false, true,
				                             mtp_cache_slots, opts_.moe_cold_tier);
				rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true,
				                          true, target_mtp_slice);
				if (rc != 0) {
					set_err(err, "speculative MTP target load_model failed (" + std::to_string(rc) + ")");
					shutdown();
					return rc;
				}
			} else {
				const ExpertSlice target_slice =
					make_moe_cache_slice(0u, 0xFFFFFFFFu, false, false,
				                             mtp_cache_slots, opts_.moe_cold_tier);
				rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true,
				                          true, target_slice);
				if (rc != 0) {
					set_err(err, "speculative MTP target load_model failed (" + std::to_string(rc) + ")");
					shutdown();
					return rc;
				}
				rc = secondary_->load_model(*mtp_store, draft_cfg_, 0u, 0u, true, true, mtp_slice);
				if (rc != 0) {
					set_err(err, "speculative MTP draft load_model failed (" + std::to_string(rc) + ")");
					shutdown();
					return rc;
				}
			}

			const uint32_t pchunk = (opts_.prefill_chunk > 0u) ? opts_.prefill_chunk
			                                                   : kDefaultPrefillChunk;
			const KvPoolConfig kv_cfg =
				build_paged_kv_config(opts_, cfg_, opts_.context_len,
			                              effective_slots_, pool_tokens, pchunk,
			                              /*allow_grow=*/true);
			rc = primary_->alloc_state_paged(kv_cfg);
			if (rc == 0 && secondary_)
				rc = secondary_->alloc_state(opts_.context_len);
			if (rc != 0) {
				set_err(err, "speculative MTP alloc_state_paged failed (" + std::to_string(rc) + ")");
				shutdown();
				return rc;
			}

			/* Keep MTP shared hidden-state slab inside a single 64 MiB Cinder DART slab. */
			constexpr size_t kMaxDartSlab = 64u * 1024u * 1024u;
			const size_t elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
			const size_t per_row_bytes = static_cast<size_t>(cfg_.mtp_hidden_dim()) * elem_bytes;
			if (per_row_bytes > 0u && kMaxDartSlab > MACRDNA_METAL_PAGE_SIZE) {
				const size_t max_rows =
					(kMaxDartSlab - MACRDNA_METAL_PAGE_SIZE) / per_row_bytes;
				const uint32_t max_chunk =
					(max_rows > 1u) ? static_cast<uint32_t>(max_rows - 1u) : 1u;
				if (opts_.prefill_chunk > max_chunk)
					opts_.prefill_chunk = max_chunk;
			}
			const size_t max_h_rows = std::max<size_t>(
				static_cast<size_t>(spec_max_verify_rows(opts_)),
				static_cast<size_t>(std::max<uint32_t>(1u, opts_.prefill_chunk)) + 1u);
			const size_t h_bytes = max_h_rows * per_row_bytes;
			const size_t slot_stride = align_up(std::max<size_t>(h_bytes, MACRDNA_METAL_PAGE_SIZE),
							    MACRDNA_METAL_PAGE_SIZE);
			rc = alloc_shared_arena(slot_stride, 1u, slot_stride, err);
			if (rc != 0) {
				shutdown();
				return rc;
			}
			break;
		}

		/* DraftMode::External */
		if (opts_.draft_model_path.empty()) {
			set_err(err, "speculative mode requires draft_model_path (or --draft-mode mtp)");
			shutdown();
			return -EINVAL;
		}
		rc = open_model_store(opts_.draft_model_path, draft_store_, err);
		if (rc != 0 || !draft_store_) {
			shutdown();
			return rc != 0 ? rc : -EIO;
		}
		rc = draft_store_->parse_model_config(draft_cfg_, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		if (draft_cfg_.vocab_size != cfg_.vocab_size) {
			set_err(err, "draft and target models must share the same vocab_size");
			shutdown();
			return -EINVAL;
		}
		if (draft_cfg_.max_seq_len > 0u && opts_.context_len > draft_cfg_.max_seq_len)
			opts_.context_len = draft_cfg_.max_seq_len;

		primary_   = make_backend(opts_.target_gpu, err);
		secondary_ = make_backend(opts_.draft_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}
		resolve_auto_hip_budget(opts_, std::max(hip_total_vram_bytes(opts_.target_gpu, primary_.get()),
							hip_total_vram_bytes(opts_.draft_gpu, secondary_.get())));

		const uint32_t ext_cache_slots =
			(opts_.target_gpu == GpuChoice::Cpu)
				? 0u
				: resolve_moe_cache_slots_for_slice(*store_, cfg_, opts_, 0u,
		                                                    cfg_.n_layers, cfg_.n_experts);
		const uint32_t pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			resolve_auto_kv_pool_tokens(
				*store_, cfg_, opts_, opts_.context_len, effective_slots_,
				opts_.target_gpu == GpuChoice::Hip, 0u, cfg_.n_layers, true, true,
				0u, 0u, ext_cache_slots),
			opts_.target_gpu == GpuChoice::Metal ? primary_->max_buffer_length() : 0u);
		const bool draft_quant_ok = kv_types_fit_model(draft_cfg_, opts_);
		EngineOptions draft_opts  = opts_;
		if (!draft_quant_ok) {
			draft_opts.kv_type_k = KvCacheType::F16;
			draft_opts.kv_type_v = KvCacheType::F16;
		}
		if (!state_formats_fit_model(draft_cfg_, draft_opts)) {
			draft_opts.cached_state_format_auto = false;
			draft_opts.cached_state_format      = draft_opts.state_format;
		}
		const uint32_t draft_pool_tokens = clamp_kv_pool_to_buffer_limit(
			draft_cfg_, draft_opts, opts_.context_len,
			opts_.draft_gpu == GpuChoice::Metal ? secondary_->max_buffer_length() : 0u);
		uint64_t metal_estimate = 0u;
		uint64_t metal_budget   = 0u;
		if (opts_.target_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(
				opts_, full_model_side(*store_, cfg_, effective_slots_,
			                               spec_max_verify_rows(opts_), pool_tokens,
			                               ext_cache_slots));
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.target_gpu, primary_.get()));
		}
		if (opts_.draft_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(
				draft_opts, full_model_side(*draft_store_, draft_cfg_, 1u, 0u, draft_pool_tokens));
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.draft_gpu, secondary_.get()));
		}
		rc = check_metal_working_set_preflight(metal_estimate, metal_budget, opts_.mode, opts_.split_layer,
						       opts_.expert_ratio, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}

		const ExpertSlice ext_target_slice = make_moe_cache_slice(
			0u, 0xFFFFFFFFu, false, false, ext_cache_slots, opts_.moe_cold_tier);
		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true,
		                          ext_target_slice);
		if (rc != 0) {
			set_err(err, "speculative target load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		rc = secondary_->load_model(*draft_store_, draft_cfg_, 0u, draft_cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "speculative draft load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pchunk =
			(opts_.prefill_chunk > 0u) ? opts_.prefill_chunk : kDefaultPrefillChunk;
		const KvPoolConfig target_kv_cfg = build_paged_kv_config(
			opts_, cfg_, opts_.context_len, effective_slots_, pool_tokens,
			std::max<uint32_t>(pchunk, opts_.draft_tokens + 1u), /*allow_grow=*/true);
		const KvPoolConfig draft_kv_cfg{
			opts_.context_len,
			1u,
			draft_pool_tokens,
			draft_opts.kv_type_k,
			draft_opts.kv_type_v,
			draft_opts.state_format,
			draft_opts.resolved_cached_state_format(),
			std::max<uint32_t>(pchunk, opts_.draft_tokens + 1u)};
		rc = primary_->alloc_state_paged(target_kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state_paged(draft_kv_cfg);
		if (rc != 0) {
			set_err(err, "speculative alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		rc = alloc_shared_arena(MACRDNA_METAL_PAGE_SIZE, 1u, MACRDNA_METAL_PAGE_SIZE, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		break;
	}

	case ExecMode::PrefillDecode: {
		primary_   = make_backend(opts_.prefill_gpu, err);
		secondary_ = make_backend(opts_.decode_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}
		/* The prefill-only producer never runs final_norm_and_lm_head_topk: skip its HeadScreen upload. */
		primary_->set_head_screen_mode(HeadScreenMode::Off);

		resolve_auto_hip_budget(opts_, std::max(hip_total_vram_bytes(opts_.prefill_gpu, primary_.get()),
							hip_total_vram_bytes(opts_.decode_gpu, secondary_.get())));
		const bool pri_discrete = (opts_.prefill_gpu == GpuChoice::Hip ||
		                           opts_.prefill_gpu == GpuChoice::Cuda);
		const bool sec_discrete =
			(opts_.decode_gpu == GpuChoice::Hip || opts_.decode_gpu == GpuChoice::Cuda);
		const uint32_t pri_pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			(opts_.kv_pool_tokens > 0u)
				? opts_.kv_pool_tokens
				: resolve_auto_kv_pool_tokens(
					  *store_, cfg_, opts_, opts_.context_len, /*n_slots=*/1u,
					  pri_discrete, 0u, cfg_.n_layers, true, true),
			opts_.prefill_gpu == GpuChoice::Metal ? primary_->max_buffer_length() : 0u);
		const uint32_t sec_pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			(opts_.kv_pool_tokens > 0u)
				? opts_.kv_pool_tokens
				: resolve_auto_kv_pool_tokens(
					  *store_, cfg_, opts_, opts_.context_len, effective_slots_,
					  sec_discrete, 0u, cfg_.n_layers, true, true),
			opts_.decode_gpu == GpuChoice::Metal ? secondary_->max_buffer_length()
							     : 0u);

		const MetalSideSpec pri_side =
			full_model_side(*store_, cfg_, /*n_slots=*/1u, 0u, pri_pool_tokens);
		const MetalSideSpec dec_side =
			full_model_side(*store_, cfg_, effective_slots_, 0u, sec_pool_tokens);
		/*
		 * The decode backend runs batched decode and short-prompt local prefill (<= pd_min_prompt_tokens):
		 * size its scratch for max(effective_slots_, min(prefill_chunk, kDefaultPrefillChunk)).
		 */
		const uint32_t dec_scratch_chunk = std::max<uint32_t>(
			effective_slots_,
			(opts_.pd_min_prompt_tokens > 0u)
				? std::min<uint32_t>(opts_.prefill_chunk, kDefaultPrefillChunk)
				: effective_slots_);
		const uint64_t decode_side_bytes = estimate_metal_side_bytes(
			with_prefill_chunk(opts_, dec_scratch_chunk), dec_side);
		if (auto_chunk) {
			const uint64_t pd_same_dev_dec = (opts_.prefill_gpu == GpuChoice::Metal &&
			                                  opts_.decode_gpu == GpuChoice::Metal)
			                                         ? decode_side_bytes
			                                         : 0u;
			opts_.prefill_chunk = resolve_auto_prefill_chunk(
				auto_prefill_chunk_device(opts_), *store_, cfg_, opts_,
				/*effective_slots=*/1u, pri_pool_tokens,
				metal_budget_bytes_for(opts_, opts_.prefill_gpu, primary_.get()),
				pd_same_dev_dec);
		}
		uint64_t metal_estimate = 0u;
		uint64_t metal_budget   = 0u;
		if (opts_.prefill_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(opts_, pri_side);
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.prefill_gpu, primary_.get()));
		}
		if (opts_.decode_gpu == GpuChoice::Metal) {
			metal_estimate += decode_side_bytes;
			metal_budget = std::max(metal_budget, metal_budget_bytes_for(opts_, opts_.decode_gpu, secondary_.get()));
		}
		rc = check_metal_working_set_preflight(metal_estimate, metal_budget, opts_.mode, opts_.split_layer,
						       opts_.expert_ratio, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}

		rc = primary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "prefill-decode primary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		if (auto_chunk) {
			opts_.prefill_chunk =
				clamp_auto_prefill_chunk(opts_.prefill_chunk, primary_->max_grouped_moe_prefill_tokens());
		}
		rc = secondary_->load_model(*store_, cfg_, 0u, cfg_.n_layers, true, true);
		if (rc != 0) {
			set_err(err, "prefill-decode secondary load_model failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pchunk =
			(opts_.prefill_chunk > 0u) ? opts_.prefill_chunk : kDefaultPrefillChunk;
		const KvPoolConfig pri_kv_cfg{opts_.context_len,
		                              /*max_slots=*/1u,
		                              pri_pool_tokens,
		                              opts_.kv_type_k,
		                              opts_.kv_type_v,
		                              opts_.state_format,
		                              opts_.resolved_cached_state_format(),
		                              pchunk};
		const KvPoolConfig sec_kv_cfg = build_paged_kv_config(
			opts_, cfg_, opts_.context_len, effective_slots_, sec_pool_tokens, pchunk,
			/*allow_grow=*/true);
		rc = primary_->alloc_state_paged(pri_kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state_paged(sec_kv_cfg);
		if (rc != 0) {
			set_err(err, "prefill-decode alloc_state_paged failed (" + std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const size_t slot_stride = compute_prefill_decode_slot_stride(
			cfg_, primary_.get(), cfg_.n_layers, opts_.context_len);
		const uint32_t slot_count = 4u;
		rc = alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		prefill_decode_slot_stride_ = slot_stride;
		break;
	}

	case ExecMode::PrefillAccel: {
		if (cfg_.n_layers < 2u) {
			set_err(err, "prefill-accel requires a model with at least 2 layers");
			shutdown();
			return -EINVAL;
		}
		if (opts_.split_layer >= cfg_.n_layers) {
			set_err(err, "prefill-accel requires --split-layer < n_layers; use --mode "
			             "prefill-decode "
			             "when all layers fit on the prefill GPU");
			shutdown();
			return -EINVAL;
		}
		primary_ = make_backend(opts_.prefill_gpu, err);
		secondary_ = make_backend(opts_.decode_gpu, err);
		if (!primary_ || !secondary_) {
			shutdown();
			return -EIO;
		}
		/* Partial-layer prefill producer loads [0, K) without lm_head: skip HeadScreen upload. */
		primary_->set_head_screen_mode(HeadScreenMode::Off);

		resolve_auto_hip_budget(
			opts_, std::max(hip_total_vram_bytes(opts_.prefill_gpu, primary_.get()),
		                        hip_total_vram_bytes(opts_.decode_gpu, secondary_.get())));
		const bool pri_discrete = (opts_.prefill_gpu == GpuChoice::Hip ||
		                           opts_.prefill_gpu == GpuChoice::Cuda);
		const bool sec_discrete =
			(opts_.decode_gpu == GpuChoice::Hip || opts_.decode_gpu == GpuChoice::Cuda);
		const uint32_t sec_pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			(opts_.kv_pool_tokens > 0u)
				? opts_.kv_pool_tokens
				: resolve_auto_kv_pool_tokens(
					  *store_, cfg_, opts_, opts_.context_len, effective_slots_,
					  sec_discrete, 0u, cfg_.n_layers, true, true),
			opts_.decode_gpu == GpuChoice::Metal ? secondary_->max_buffer_length()
							     : 0u);
		const MetalSideSpec dec_side =
			full_model_side(*store_, cfg_, effective_slots_, 0u, sec_pool_tokens);
		const uint64_t initial_dec_bytes = estimate_metal_side_bytes(
			with_prefill_chunk(opts_, std::max(effective_slots_, opts_.prefill_chunk)),
			dec_side);

		uint64_t prefill_budget_bytes = 0u;
		uint64_t same_device_dec_bytes = 0u;
		if (opts_.prefill_gpu == GpuChoice::Hip) {
			const uint64_t hb = static_cast<uint64_t>(resolve_hip_budget_bytes(opts_));
			if (opts_.decode_gpu == GpuChoice::Hip) {
				const EngineOptions dec_opts = with_prefill_chunk(
					opts_, std::max(effective_slots_, opts_.prefill_chunk));
				const uint64_t sec_hip_bytes =
					estimate_hip_resident_bytes(
						*store_, cfg_, dec_opts, opts_.context_len,
						effective_slots_, /*hist_slots=*/0u, 0u,
						cfg_.n_layers, /*has_embed=*/true,
						/*has_head=*/true, /*offloaded_experts=*/0u) +
					static_cast<uint64_t>(sec_pool_tokens) *
						count_paged_kv_layers(cfg_, 0u, cfg_.n_layers) *
						kv_pool_token_bytes(cfg_, dec_opts) +
					estimate_scratch_vram_bytes(
						cfg_, dec_opts, /*experts_only=*/false,
						/*has_head=*/true, opts_.context_len);
				if (sec_hip_bytes >= hb) {
					set_err(err, "prefill-accel: full decode model already "
					             "exhausts the shared "
					             "HIP VRAM budget");
					shutdown();
					return -ENOMEM;
				}
				prefill_budget_bytes = hb - sec_hip_bytes;
				same_device_dec_bytes = sec_hip_bytes;
			} else {
				prefill_budget_bytes = hb;
			}
		} else if (opts_.prefill_gpu == GpuChoice::Metal) {
			const uint64_t mb =
				metal_budget_bytes_for(opts_, GpuChoice::Metal, primary_.get());
			if (mb > 0u) {
				if (opts_.decode_gpu == GpuChoice::Metal) {
					if (initial_dec_bytes >= mb) {
						rc = check_metal_working_set_preflight(
							initial_dec_bytes, mb, opts_.mode,
							opts_.split_layer, opts_.expert_ratio, err);
						if (rc == 0) {
							set_err(err, "prefill-accel: full decode "
							             "model already "
							             "exhausts the shared Metal "
							             "working-set budget");
							rc = -ENOMEM;
						}
						shutdown();
						return rc;
					}
					prefill_budget_bytes = mb - initial_dec_bytes;
					same_device_dec_bytes = initial_dec_bytes;
				} else {
					prefill_budget_bytes = mb;
				}
			}
		}

		resolved_split_layer_ = resolve_prefill_accel_split_layer(*store_, cfg_, opts_,
		                                                          prefill_budget_bytes);
		if (resolved_split_layer_ == 0u || resolved_split_layer_ >= cfg_.n_layers) {
			set_err(err, "prefill-accel: layer 0 does not fit within the prefill GPU "
			             "VRAM budget");
			shutdown();
			return -ENOMEM;
		}

		const uint32_t pri_pool_tokens = clamp_kv_pool_to_buffer_limit(
			cfg_, opts_,
			(opts_.kv_pool_tokens > 0u)
				? opts_.kv_pool_tokens
				: resolve_auto_kv_pool_tokens(
					  *store_, cfg_, opts_, opts_.context_len, /*n_slots=*/1u,
					  pri_discrete, 0u, resolved_split_layer_,
					  /*has_embed=*/true, /*has_head=*/false,
					  /*hip_offloaded_experts=*/0u, same_device_dec_bytes),
			opts_.prefill_gpu == GpuChoice::Metal ? primary_->max_buffer_length() : 0u);

		if (auto_chunk) {
			opts_.prefill_chunk = resolve_auto_prefill_chunk(
				auto_prefill_chunk_device(opts_), *store_, cfg_, opts_,
				/*effective_slots=*/1u, pri_pool_tokens,
				metal_budget_bytes_for(opts_, opts_.prefill_gpu, primary_.get()),
				same_device_dec_bytes,
				/*layer_end=*/resolved_split_layer_, /*has_head=*/false);
		}
		/* Keep BoundaryHidden ring payloads within 16 MiB per slot (64 MiB 4-slot DART arena). */
		constexpr size_t kMaxPrefillAccelSlot = 16u * 1024u * 1024u;
		const size_t h_elem_bytes = opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t h_tok_bytes = static_cast<size_t>(cfg_.residual_dim()) * h_elem_bytes;
		auto clamp_boundary_hidden_chunk = [&]() {
			if (h_tok_bytes > 0u) {
				const uint32_t max_chunk = std::max<uint32_t>(
					1u,
					static_cast<uint32_t>(kMaxPrefillAccelSlot / h_tok_bytes));
				if (opts_.prefill_chunk > max_chunk)
					opts_.prefill_chunk = max_chunk;
			}
		};
		clamp_boundary_hidden_chunk();

		MetalSideSpec pri_side =
			full_model_side(*store_, cfg_, /*n_slots=*/1u, 0u, pri_pool_tokens);
		pri_side.layer_end = resolved_split_layer_;
		pri_side.has_head = false;
		const uint64_t decode_side_bytes = estimate_metal_side_bytes(
			with_prefill_chunk(opts_, std::max(effective_slots_, opts_.prefill_chunk)),
			dec_side);

		uint64_t metal_estimate = 0u;
		uint64_t metal_budget = 0u;
		if (opts_.prefill_gpu == GpuChoice::Metal) {
			metal_estimate += estimate_metal_side_bytes(opts_, pri_side);
			metal_budget = std::max(
				metal_budget,
				metal_budget_bytes_for(opts_, opts_.prefill_gpu, primary_.get()));
		}
		if (opts_.decode_gpu == GpuChoice::Metal) {
			metal_estimate += decode_side_bytes;
			metal_budget = std::max(
				metal_budget,
				metal_budget_bytes_for(opts_, opts_.decode_gpu, secondary_.get()));
		}
		rc = check_metal_working_set_preflight(metal_estimate, metal_budget, opts_.mode,
		                                       resolved_split_layer_, opts_.expert_ratio,
		                                       err);
		if (rc != 0) {
			shutdown();
			return rc;
		}

		rc = primary_->load_model(*store_, cfg_, 0u, resolved_split_layer_,
		                          /*load_embed=*/true, /*load_head=*/false);
		if (rc != 0) {
			set_err(err, "prefill-accel primary load_model failed (" +
			                     std::to_string(rc) + ")");
			shutdown();
			return rc;
		}
		if (auto_chunk) {
			opts_.prefill_chunk = clamp_auto_prefill_chunk(
				opts_.prefill_chunk, primary_->max_grouped_moe_prefill_tokens());
			clamp_boundary_hidden_chunk();
		}
		rc = secondary_->load_model(*store_, cfg_, 0u, cfg_.n_layers,
		                            /*load_embed=*/true, /*load_head=*/true);
		if (rc != 0) {
			set_err(err, "prefill-accel secondary load_model failed (" +
			                     std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const uint32_t pchunk =
			(opts_.prefill_chunk > 0u) ? opts_.prefill_chunk : kDefaultPrefillChunk;
		const KvPoolConfig pri_kv_cfg{opts_.context_len,
		                              /*max_slots=*/1u,
		                              pri_pool_tokens,
		                              opts_.kv_type_k,
		                              opts_.kv_type_v,
		                              opts_.state_format,
		                              opts_.resolved_cached_state_format(),
		                              pchunk};
		const KvPoolConfig sec_kv_cfg = build_paged_kv_config(
			opts_, cfg_, opts_.context_len, effective_slots_, sec_pool_tokens, pchunk,
			/*allow_grow=*/true);
		rc = primary_->alloc_state_paged(pri_kv_cfg);
		if (rc == 0)
			rc = secondary_->alloc_state_paged(sec_kv_cfg);
		if (rc != 0) {
			set_err(err, "prefill-accel alloc_state_paged failed (" +
			                     std::to_string(rc) + ")");
			shutdown();
			return rc;
		}

		const size_t state_stride = compute_prefill_decode_slot_stride(
			cfg_, primary_.get(), resolved_split_layer_, opts_.context_len);
		const size_t hidden_stride = static_cast<size_t>(opts_.prefill_chunk) * h_tok_bytes;
		const size_t slot_stride =
			align_up(std::max({state_stride, hidden_stride,
		                           static_cast<size_t>(MACRDNA_METAL_PAGE_SIZE)}),
		                 MACRDNA_METAL_PAGE_SIZE);
		const uint32_t slot_count = 4u;
		rc = alloc_shared_arena(slot_stride * slot_count, slot_count, slot_stride, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
		prefill_decode_slot_stride_ = slot_stride;
		break;
	}

	default:
		set_err(err, "unsupported ExecMode");
		shutdown();
		return -EINVAL;
	}

	if (opts_.mode == ExecMode::Speculative) {
		if (!opts_.adaptive_draft_explicit && !opts_.draft_tokens_explicit &&
		    opts_.target_gpu != GpuChoice::Cpu) {
			opts_.adaptive_draft.enabled = true;
		}
		spec_hold_cost_curve_.reset();
		spec_hold_cost_curve_.default_draft_ratio =
			(opts_.draft_mode == DraftMode::Ngram)
				? 0.0
				: ((opts_.draft_mode == DraftMode::DFlash2 ||
		                    opts_.draft_mode == DraftMode::Eagle3)
		                           ? 0.08
		                           : 0.12);
		spec_hold_cost_curve_.draft_cost_parallel =
			(opts_.draft_mode == DraftMode::DFlash2 || opts_.draft_mode == DraftMode::Ngram);
	}

	if (!cfg_.is_bidirectional()) {
		bool portable = false;
		const bool has_rec_delta_s =
			model_has_recurrent_delta_s(cfg_) ||
			(opts_.mode == ExecMode::Speculative && opts_.draft_mode == DraftMode::External &&
			 draft_store_ != nullptr && model_has_recurrent_delta_s(draft_cfg_));
		const ModelConfig *dcfg =
			(opts_.mode == ExecMode::Speculative &&
			 opts_.draft_mode == DraftMode::External && draft_store_ != nullptr)
				? &draft_cfg_
				: nullptr;
		prefix_ns_hash_ = compute_prefix_namespace(
			opts_, cfg_, *store_, draft_store_.get(), dcfg, tok_,
			primary_.get(), secondary_.get(), resolved_split_layer_,
			resolved_hip_experts_, has_rec_delta_s, portable);
		prefix_portable_pure_kv_ = portable;
	}

	if (!cfg_.is_bidirectional() && opts_.prefix_cache_slots > 0u &&
	    opts_.prefix_cache_mb > 0u) {
		PrefixCacheConfig pcfg;
		pcfg.max_slots       = opts_.prefix_cache_slots;
		pcfg.max_bytes       = opts_.prefix_cache_mb * 1024ull * 1024ull;
		pcfg.history_spacing = opts_.cache_history_spacing;
		/* Hybrid/recurrent, PLE, QSA/DSA, Inkling 2, and speculative topologies
		 * require exact checkpoint boundaries — preserve anchor checkpoints.
		 * In expert-split mode secondary_ holds only routed experts (no KV state),
		 * so pure-KV classification follows primary_. */
		const bool all_pure_kv =
			primary_ && primary_->is_portable_pure_kv() &&
			(!secondary_ || opts_.mode == ExecMode::ExpertSplit ||
			 secondary_->is_portable_pure_kv()) &&
			opts_.mode != ExecMode::Speculative;
		pcfg.is_hybrid = !all_pure_kv;
		if (opts_.prefix_cache_disk_mb > 0u) {
			pcfg.disk.namespace_hash   = prefix_ns_hash_;
			pcfg.disk.portable_pure_kv = prefix_portable_pure_kv_;
			pcfg.disk.dir = opts_.prefix_cache_dir.empty()
						? default_prefix_cache_dir()
						: expand_tilde_path(opts_.prefix_cache_dir);
			pcfg.disk.max_disk_bytes =
				static_cast<uint64_t>(opts_.prefix_cache_disk_mb) * 1024ull * 1024ull;
			pcfg.disk.max_daily_write_bytes =
				static_cast<uint64_t>(opts_.prefix_cache_disk_writes_gb) * 1024ull * 1024ull * 1024ull;
		}
		prefix_cache_ = std::make_unique<PrefixCache>(pcfg);
	}

	if (!cfg_.is_bidirectional()) {
		KvSwapConfig scfg{};
		scfg.max_ram_bytes =
			static_cast<uint64_t>(opts_.kv_swap_ram_mb) * 1024ull * 1024ull;
		scfg.max_disk_bytes =
			static_cast<uint64_t>(opts_.kv_swap_disk_mb) * 1024ull * 1024ull;
		scfg.max_daily_write_bytes = static_cast<uint64_t>(opts_.kv_swap_disk_writes_gb) *
		                             1024ull * 1024ull * 1024ull;
		scfg.dir = opts_.kv_swap_dir.empty() ? default_kv_swap_dir()
		                                     : expand_tilde_path(opts_.kv_swap_dir);
		kv_swap_store_ = std::make_unique<KvSwapStore>();
		std::string sw_err;
		int sw_rc = kv_swap_store_->open(scfg, &sw_err);
		if (sw_rc != 0) {
			set_err(err, "kv swap store init failed: " + sw_err);
			shutdown();
			return sw_rc;
		}
	}

	/* Load startup runtime LoRA adapters (--lora [<name>=]<path>[:<scale>]) before HeadScreen claims residual VRAM. */
	size_t unnamed_idx = 0u;
	for (const LoraSpec &spec : opts_.loras) {
		const std::string reg_name =
			spec.name.empty() ? ("__default_" + std::to_string(unnamed_idx++))
					  : spec.name;
		int lrc = load_lora(reg_name, spec.path, spec.scale, spec.default_active, err);
		if (lrc != 0) {
			shutdown();
			return lrc;
		}
	}

	/*
	 * The optional HeadScreen index goes last so it only uses VRAM left after weights, KV, and startup LoRAs, and
	 * leaves room for the prefill scratch allocated on first use. An external draft model only ever runs its dense head.
	 */
	if (!cfg_.is_encoder_only()) {
		const uint64_t base_hs_reserve = estimate_scratch_vram_bytes(
			cfg_, opts_, /*experts_only=*/false, /*has_head=*/true, opts_.context_len);
		const uint64_t kv_tok_bytes = kv_pool_token_bytes(cfg_, opts_);
		auto deferred_kv_reserve = [&](ComputeBackend *be, uint32_t l0,
		                               uint32_t l1) -> uint64_t {
			if (!be || kv_tok_bytes == 0u)
				return 0u;
			const KvPoolStats st = be->kv_pool_stats();
			if (st.total_blocks == 0u || st.max_blocks <= st.total_blocks)
				return 0u;
			const uint64_t growth_tokens =
				static_cast<uint64_t>(st.max_blocks - st.total_blocks) *
				kKvBlockSize;
			return growth_tokens * count_paged_kv_layers(cfg_, l0, l1) * kv_tok_bytes;
		};
		const uint32_t pri_l1 = (opts_.mode == ExecMode::LayerSplit) ? resolved_split_layer_
		                                                             : cfg_.n_layers;
		const uint32_t sec_l0 =
			(opts_.mode == ExecMode::LayerSplit) ? resolved_split_layer_ : 0u;
		if (primary_) {
			primary_->prepare_head_screen(
				base_hs_reserve + deferred_kv_reserve(primary_.get(), 0u, pri_l1));
		}
		if (secondary_ && opts_.mode != ExecMode::Speculative) {
			secondary_->prepare_head_screen(
				base_hs_reserve +
				deferred_kv_reserve(secondary_.get(), sec_l0, cfg_.n_layers));
		}
	}

	if (opts_.mode == ExecMode::Speculative && opts_.spec_calibrate_hold_costs && primary_ &&
	    !cfg_.is_bidirectional() && primary_->bind_thread() == 0) {
		static constexpr uint32_t kProbeWidths[] = {1u, 2u, 4u, 8u, 16u};
		const uint32_t max_w = std::min<uint32_t>(
			{SpecHoldCostCurve::kMaxWidth, spec_max_verify_rows(opts_),
			 std::max<uint32_t>(1u, opts_.context_len / 2u)});
		const bool try_head_screen =
			(opts_.head_screen != HeadScreenMode::Off) && !opts_.dump_logits;
		const uint32_t hs_top_k =
			std::clamp<uint32_t>(opts_.top_k > 0u ? opts_.top_k : 1u, 1u, kCompactLogitMaxK);
		std::vector<int32_t>         probe_toks(max_w, 0);
		std::vector<CompactLogitRow> probe_compact(max_w);
		std::vector<float>           probe_logits;
		for (uint32_t m : kProbeWidths) {
			if (m > max_w)
				continue;
			primary_->reset_slot(0u);
			const auto t0 = std::chrono::steady_clock::now();
			int prc = 0;
			if (cfg_.needs_ple_tokens())
				prc = primary_->set_ple_tokens(probe_toks.data(), 0u, m);
			if (prc == 0)
				prc = primary_->embed_tokens(probe_toks.data(), m);
			if (prc == 0)
				prc = primary_->run_layer_range(0u, cfg_.n_layers, 0u, m);
			if (prc == 0) {
				if (try_head_screen) {
					prc = primary_->final_norm_and_lm_head_topk(
						m, false, hs_top_k, probe_compact.data());
					if (prc == -ENOTSUP) {
						if (probe_logits.size() < static_cast<size_t>(max_w) * cfg_.vocab_size)
							probe_logits.resize(static_cast<size_t>(max_w) * cfg_.vocab_size);
						prc = primary_->final_norm_and_lm_head(m, false, probe_logits.data());
					}
				} else {
					if (probe_logits.size() < static_cast<size_t>(max_w) * cfg_.vocab_size)
						probe_logits.resize(static_cast<size_t>(max_w) * cfg_.vocab_size);
					prc = primary_->final_norm_and_lm_head(m, false, probe_logits.data());
				}
			}
			if (prc == 0)
				prc = primary_->sync();
			const auto t1 = std::chrono::steady_clock::now();
			primary_->reset_slot(0u);
			if (prc == 0) {
				const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
				spec_hold_cost_curve_.record_verify_ms(m, ms);
			}
		}
	}

	init_exec_state();
	effective_kv_seq_limit_ = compute_effective_kv_seq_limit();
	refresh_kv_pool_stats();
	return 0;
}

int DualGpuEngine::load_lora(const std::string &name, const std::string &path, float default_scale,
                             bool default_active, std::string *err)
{
	if (!primary_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	if (exec_pd_active()) {
		set_err(err, "cannot load LoRA adapter while disaggregated prefill is active");
		return -EBUSY;
	}
	if (name.empty() || name.size() > 128u || name[0] == '-' || name == "." || name == "..") {
		set_err(err, "invalid LoRA adapter name '" + name + "'");
		return -EINVAL;
	}
	for (unsigned char c : name) {
		if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) {
			set_err(err, "invalid LoRA adapter name '" + name + "'");
			return -EINVAL;
		}
	}
	if (!std::isfinite(default_scale)) {
		set_err(err, "LoRA scale must be finite");
		return -EINVAL;
	}

	/* Ensure no active/draining entry shares the same name before loading weights. */
	uint32_t new_id = 0u;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		for (const RegisteredLora &r : lora_registry_) {
			if (r.name == name) {
				set_err(err, "LoRA adapter '" + name + "' is already loaded");
				return -EEXIST;
			}
		}
		new_id = next_lora_id_++;
		if (new_id == 0u)
			new_id = next_lora_id_++;
	}

	LoraAdapter adapter;
	int rc = load_lora_adapter(path, &cfg_, adapter, err);
	if (rc != 0)
		return rc;

	const bool load_secondary = (secondary_ != nullptr && opts_.mode != ExecMode::Speculative);
	if (primary_->bind_thread() != 0) {
		set_err(err, "primary backend bind_thread failed while loading LoRA");
		return -EIO;
	}
	rc = primary_->load_lora_adapter(new_id, adapter, err);
	if (rc != 0)
		return rc;
	if (load_secondary) {
		if (secondary_->bind_thread() != 0) {
			primary_->unload_lora_adapter(new_id);
			set_err(err, "secondary backend bind_thread failed while loading LoRA");
			return -EIO;
		}
		rc = secondary_->load_lora_adapter(new_id, adapter, err);
		if (rc != 0) {
			primary_->unload_lora_adapter(new_id);
			return rc;
		}
	}

	uint32_t rank_max = 0u;
	for (const LoraTensor &t : adapter.tensors)
		rank_max = std::max(rank_max, t.rank);

	RegisteredLora entry;
	entry.id = new_id;
	entry.name = name;
	entry.path = path;
	entry.format = adapter.format;
	entry.default_scale = default_scale;
	entry.default_active = default_active;
	entry.rank_max = rank_max;
	entry.target_count = adapter.tensors.size();
	entry.memory_bytes = adapter.memory_bytes();
	entry.fingerprint = adapter.content_fingerprint;
	entry.draining = false;
	entry.active_refs = 0u;

	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		for (const RegisteredLora &r : lora_registry_) {
			if (r.name == name) {
				primary_->unload_lora_adapter(new_id);
				if (load_secondary)
					secondary_->unload_lora_adapter(new_id);
				set_err(err, "LoRA adapter '" + name + "' is already loaded");
				return -EEXIST;
			}
		}
		lora_registry_.push_back(std::move(entry));
		lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
	return 0;
}

int DualGpuEngine::unload_lora(const std::string &name, std::string *err)
{
	if (!primary_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	bool unload_now = false;
	uint32_t unload_id = 0u;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		auto it = std::find_if(lora_registry_.begin(), lora_registry_.end(),
		                       [&](const RegisteredLora &r) { return r.name == name; });
		if (it == lora_registry_.end()) {
			set_err(err, "LoRA adapter not found: " + name);
			return -ENOENT;
		}
		it->draining = true;
		it->default_active = false;
		if (it->active_refs == 0u && !exec_pd_active()) {
			unload_id = it->id;
			unload_now = true;
			lora_registry_.erase(it);
		}
		lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
	if (unload_now) {
		if (primary_ && primary_->bind_thread() == 0)
			primary_->unload_lora_adapter(unload_id);
		if (secondary_ && opts_.mode != ExecMode::Speculative &&
		    secondary_->bind_thread() == 0)
			secondary_->unload_lora_adapter(unload_id);
	}
	return 0;
}

std::vector<LoadedLoraInfo> DualGpuEngine::list_loras() const
{
	std::vector<LoadedLoraInfo> out;
	std::lock_guard<std::mutex> lk(lora_mu_);
	out.reserve(lora_registry_.size());
	for (const RegisteredLora &r : lora_registry_) {
		LoadedLoraInfo info;
		info.id = r.id;
		info.name = r.name;
		info.path = r.path;
		info.format = r.format;
		info.default_scale = r.default_scale;
		info.default_active = r.default_active;
		info.rank_max = r.rank_max;
		info.target_count = r.target_count;
		info.memory_bytes = r.memory_bytes;
		info.draining = r.draining;
		out.push_back(std::move(info));
	}
	return out;
}

int DualGpuEngine::resolve_request_loras(const GenerateRequest &req,
                                         std::vector<ActiveLoraBinding> &out_bindings,
                                         uint64_t &out_sig, std::string *err)
{
	out_bindings.clear();
	out_sig = 0u;

	struct SigItem {
		uint32_t id = 0u;
		float scale = 1.0f;
		std::array<uint8_t, 16> fp{};
	};
	std::vector<SigItem> selected;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		if (req.has_explicit_loras) {
			std::vector<size_t> matched_indices;
			matched_indices.reserve(req.loras.size());
			for (const LoraRequestItem &want : req.loras) {
				if (want.has_scale && !std::isfinite(want.scale)) {
					set_err(err, "LoRA scale must be finite");
					return -EINVAL;
				}
				auto it = std::find_if(lora_registry_.begin(), lora_registry_.end(),
				                       [&](const RegisteredLora &r) {
							       return r.name == want.name &&
					                              !r.draining;
						       });
				if (it == lora_registry_.end()) {
					set_err(err, "LoRA adapter not found: " + want.name);
					return -ENOENT;
				}
				const size_t idx = static_cast<size_t>(it - lora_registry_.begin());
				if (std::find(matched_indices.begin(), matched_indices.end(),
				              idx) != matched_indices.end()) {
					set_err(err,
					        "duplicate LoRA adapter in request: " + want.name);
					return -EINVAL;
				}
				matched_indices.push_back(idx);
				const float eff_scale =
					want.has_scale ? want.scale : it->default_scale;
				if (eff_scale != 0.0f) {
					selected.push_back(
						SigItem{it->id, eff_scale, it->fingerprint});
				}
			}
			for (const SigItem &s : selected) {
				for (RegisteredLora &r : lora_registry_) {
					if (r.id == s.id) {
						r.active_refs++;
						break;
					}
				}
			}
		} else {
			for (RegisteredLora &r : lora_registry_) {
				if (r.default_active && !r.draining && r.default_scale != 0.0f) {
					r.active_refs++;
					selected.push_back(
						SigItem{r.id, r.default_scale, r.fingerprint});
				}
			}
		}
	}

	if (selected.empty())
		return 0;

	std::sort(selected.begin(), selected.end(),
	          [](const SigItem &a, const SigItem &b) { return a.id < b.id; });
	out_bindings.reserve(selected.size());
	std::vector<uint8_t> hbuf;
	hbuf.reserve(32u + selected.size() * 20u);
	append_str(hbuf, "cinder:lora_sig:v1");
	for (const SigItem &s : selected) {
		out_bindings.push_back(ActiveLoraBinding{s.id, s.scale});
		append_pod(hbuf, s.fp.data(), s.fp.size());
		uint32_t sb = 0u;
		std::memcpy(&sb, &s.scale, sizeof(sb));
		append_val(hbuf, sb);
	}
	const Digest16 dig = sha256_prefix16(hbuf.data(), hbuf.size());
	uint64_t sig = 0u;
	std::memcpy(&sig, dig.data(), sizeof(sig));
	out_sig = (sig == 0u) ? 1u : sig;
	return 0;
}

void DualGpuEngine::release_request_loras(std::vector<ActiveLoraBinding> &bindings)
{
	if (bindings.empty())
		return;
	std::lock_guard<std::mutex> lk(lora_mu_);
	for (const ActiveLoraBinding &b : bindings) {
		for (RegisteredLora &r : lora_registry_) {
			if (r.id == b.adapter_id && r.active_refs > 0u) {
				r.active_refs--;
				break;
			}
		}
	}
	bindings.clear();
}

std::vector<ActiveLoraBinding> DualGpuEngine::default_active_loras() const
{
	std::vector<ActiveLoraBinding> out;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		for (const RegisteredLora &r : lora_registry_) {
			if (r.default_active && !r.draining && r.default_scale != 0.0f)
				out.push_back(ActiveLoraBinding{r.id, r.default_scale});
		}
	}
	std::sort(out.begin(), out.end(),
	          [](const ActiveLoraBinding &a, const ActiveLoraBinding &b) {
			  return a.adapter_id < b.adapter_id;
		  });
	return out;
}

void DualGpuEngine::sweep_draining_loras()
{
	if (exec_pd_active())
		return;
	std::vector<uint32_t> to_unload;

	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		auto it = lora_registry_.begin();
		while (it != lora_registry_.end()) {
			if (it->draining && it->active_refs == 0u) {
				to_unload.push_back(it->id);
				it = lora_registry_.erase(it);
			} else {
				++it;
			}
		}
		if (!to_unload.empty())
			lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
	for (uint32_t id : to_unload) {
		if (primary_ && primary_->bind_thread() == 0)
			primary_->unload_lora_adapter(id);
		if (secondary_ && opts_.mode != ExecMode::Speculative &&
		    secondary_->bind_thread() == 0)
			secondary_->unload_lora_adapter(id);
	}
}

int DualGpuEngine::generate(const std::vector<int32_t> &prompt_ids,
			    uint32_t max_tokens,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err)
{
	GenerateRequest req;
	req.prompt_ids = prompt_ids;
	req.max_tokens = max_tokens;
	return generate(req, stats, on_token, err);
}

int DualGpuEngine::generate(const GenerateRequest &req,
			    RunStats &stats,
			    const TokenCallback &on_token,
			    std::string *err)
{
	stats = RunStats{};
	if (!primary_ || !exec_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	if (cfg_.is_encoder_only()) {
		set_err(err, "model does not support text generation");
		return -ENOTSUP;
	}
	if (exec_has_work()) {
		set_err(err, "engine already has active batch work");
		return -EBUSY;
	}
	if (req.prompt_ids.empty()) {
		set_err(err, "prompt_ids is empty");
		return -EINVAL;
	}
	if (req.prompt_ids.size() > opts_.context_len) {
		set_err(err, "prompt length exceeds context_len");
		return -EINVAL;
	}
	if (req.prompt_ids.size() > effective_kv_seq_limit()) {
		set_err(err, "prompt exceeds --kv-pool-tokens capacity");
		return -ENOSPC;
	}

	bool done = false;
	int  done_rc = 0;
	std::string done_err;

	BatchSubmitItem item{};
	item.req      = req;
	item.on_token = on_token;
	item.on_done  = [&](int rc, const RunStats &st, const std::string &e) {
		done_rc  = rc;
		stats    = st;
		done_err = e;
		done     = true;
	};

	int src_rc = submit_batch_request(std::move(item));
	if (src_rc != 0) {
		set_err(err, "failed to submit request (" + std::to_string(src_rc) + ")");
		return src_rc;
	}

	std::string step_err;
	while (!done) {
		bool more = step_batch(&step_err, /*has_external_waiters=*/false);
		if (!more && !done)
			break;
	}

	if (!done) {
		set_err(err, !step_err.empty() ? step_err : "request did not complete");
		return -EIO;
	}
	if (done_rc != 0 && err)
		*err = !done_err.empty() ? done_err : step_err;
	return done_rc;
}

} /* namespace cinder */
