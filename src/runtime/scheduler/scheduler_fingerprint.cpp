#include "runtime/scheduler/internal/scheduler_impl.h"
#include "core/mla_model.h"
#include "core/rope_math.h"
#include "fit/model_memory_geometry.h"
#include "runtime/cache/prefix_disk_store.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <utility>
#include <vector>

namespace cinder
{

namespace scheduler_internal
{
namespace
{

/*
 * Elements of one cached K row: the compressed [c_kv | k_pe] latent of an MLA model (the row of its single
 * "KV head"), otherwise one KV head's head_dim.
 */
uint32_t kv_cache_row_elems(const ModelConfig &cfg)
{
	return cfg.uses_mla() ? static_cast<uint32_t>(mla_compressed_kv_row_elems(cfg.mla))
	                      : cfg.head_dim;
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
} /* namespace */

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
Digest32 compute_store_fingerprint(const ModelStore &store, const ModelConfig *cfg,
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
		TensorView tv;
	};
	std::vector<TDesc> tensors;
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		tensors.push_back(TDesc{name, tv});
	});
	std::sort(tensors.begin(), tensors.end(),
	          [](const TDesc &a, const TDesc &b) { return a.name < b.name; });
	const uint32_t nt = static_cast<uint32_t>(tensors.size());
	append_val(buf, nt);

	for (const auto &td : tensors) {
		append_str(buf, td.name);
		const uint32_t fmt = static_cast<uint32_t>(td.tv.format);
		const uint32_t type = static_cast<uint32_t>(td.tv.type);
		const uint64_t tot = static_cast<uint64_t>(td.tv.total_nbytes());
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
		uint64_t byte_count = 0u;
		uint8_t bytes[192]{};
		uint8_t len = 0u;
	};
	std::vector<SourceSample> samples;
	samples.reserve(tensors.size());
	store.for_each_fingerprint_source(
		[&](const std::string &name, const uint8_t *p, size_t len) {
			if (!p || len == 0u)
				return;
			SourceSample s;
			s.name = name;
			s.byte_count = static_cast<uint64_t>(len);
			if (len <= 192u) {
				std::memcpy(s.bytes, p, len);
				s.len = static_cast<uint8_t>(len);
			} else {
				const size_t mid = (len / 2u) - 32u;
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
		const uint8_t has_cfg = 1u;
		append_val(buf, has_cfg);
		cfg->append_forward_identity(buf);
	}
	if (tok) {
		append_val(buf, tok->vocab_size());
		append_val(buf, tok->bos_id());
		append_val(buf, tok->eos_id());
		const uint8_t tflags =
			(tok->is_gpt2_bpe() ? 1u : 0u) | (tok->add_bos_default() ? 2u : 0u);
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
		(opts.mode == ExecMode::SingleCpu || opts.mode == ExecMode::SingleMetal ||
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
		const uint32_t pk = primary ? static_cast<uint32_t>(primary->kind()) : 0xFFFFFFFFu;
		const uint32_t sk =
			secondary ? static_cast<uint32_t>(secondary->kind()) : 0xFFFFFFFFu;
		const uint32_t kv_k = static_cast<uint32_t>(opts.kv_type_k);
		const uint32_t kv_v = static_cast<uint32_t>(opts.kv_type_v);
		const uint32_t dm = static_cast<uint32_t>(opts.draft_mode);
		const uint8_t wf32 = opts.wire_f32 ? 1u : 0u;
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
				append_str(buf,
				           std::string("live_state:") +
				                   recurrent_state_format_name(opts.state_format));
			const RecurrentStateFormat cached_sf = opts.resolved_cached_state_format();
			if (cached_sf != RecurrentStateFormat::Fp32)
				append_str(buf, std::string("state:") +
				                        recurrent_state_format_name(cached_sf));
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

uint32_t effective_context_len(const ModelConfig &cfg, const EngineOptions &opts)
{
	if (opts.context_len == 0u)
		return cfg.max_seq_len > 0u ? cfg.max_seq_len : 2048u;
	if (cfg.max_seq_len > 0u && opts.context_len > cfg.max_seq_len)
		return cfg.max_seq_len;
	return opts.context_len;
}

uint32_t effective_batch_slots(const EngineOptions &opts)
{
	return std::clamp(opts.max_batch_size, 1u, kMaxBatchSlots);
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
	const RecurrentStateFormat live_sf = opts.state_format;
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
		if (s_elems > 0u && (!recurrent_state_valid_for_elems(live_sf, s_elems) ||
		                     !recurrent_state_valid_for_elems(cached_sf, s_elems)))
			return false;
	}
	return true;
}

uint64_t estimate_layer_state_vram_bytes(const ModelConfig &cfg, uint32_t layer, uint32_t ctx_len,
                                         uint32_t hist_slots, uint32_t n_slots,
                                         const EngineOptions &opts, bool include_paged_kv)
{
	const uint32_t eff_slots = std::max<uint32_t>(1u, n_slots);
	const uint32_t rec_hist = cfg.is_inkling2() ? 0u : (hist_slots + 1u);
	const uint32_t base_pchunk =
		(opts.prefill_chunk > 0u) ? opts.prefill_chunk : kDefaultPrefillChunk;
	const uint32_t verify_rows =
		(opts.mode == ExecMode::Speculative) ? spec_max_verify_rows(opts) : 0u;
	const uint32_t eff_pchunk = std::max<uint32_t>(base_pchunk, verify_rows);
	const PartitionStateEstimate est = estimate_partition_state_bytes(
		cfg, layer, layer + 1u, ctx_len, eff_pchunk, eff_slots, eff_slots, rec_hist,
		opts.kv_type_k, opts.kv_type_v, opts.state_format, include_paged_kv);
	return est.total_bytes(ctx_len, eff_slots, opts.kv_pool_tokens);
}
} /* namespace scheduler_internal */

} /* namespace cinder */
