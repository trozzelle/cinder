/*
 * Cinder: fit/model_fit/footprint_inspect.cpp
 *
 * Pure zero-GPU model footprint inspection and mmproj sizing.
 * Strictly format-agnostic per ADR 0002 (never references WeightFormat::*; accounts
 * multi-plane weights via TensorView::total_nbytes()).
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "core/engine_config.h"
#include "core/model_config.h"
#include "core/vision_config.h"
#include "fit/model_fit.h"
#include "fit/model_memory_geometry.h"
#include "fit/quant_isq.h"
#include "formats/model_store.h"
#include "formats/safetensors_hf.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>
#include "core/audio_vlm_config.h"
#include "core/isq_types.h"
#include "core/kv_types.h"
#include <cstddef>
#include <vector>

namespace cinder
{
namespace
{

uint64_t measure_snac_safetensors_bytes(const std::string &path)
{
	if (path.empty())
		return 0u;
	SafetensorsHfArchive dec_arch;
	if (dec_arch.open_weights_only(path) == 0) {
		uint64_t total = 0u;
		for (const auto &kv : dec_arch.raw_tensors()) {
			uint64_t elems = 1u;
			bool overflow = false;
			for (uint64_t d : kv.second.shape) {
				if (__builtin_mul_overflow(elems, d, &elems)) {
					overflow = true;
					break;
				}
			}
			uint64_t tbytes = 0u;
			if (!overflow &&
			    !__builtin_mul_overflow(elems, static_cast<uint64_t>(sizeof(float)),
			                            &tbytes)) {
				uint64_t sum = 0u;
				if (!__builtin_add_overflow(total, tbytes, &sum))
					total = sum;
				else
					return std::numeric_limits<uint64_t>::max();
			}
		}
		return total;
	}
	struct stat st = {};
	if (::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
		return static_cast<uint64_t>(st.st_size);
	return 0u;
}

uint64_t probe_orpheus_snac_bytes(const OrpheusTtsConfig &oc)
{
	constexpr uint64_t kDefaultSnac24kHzBytes = 80ull * fit_detail::kMiB;
	if (!oc.snac_model_path.empty()) {
		const uint64_t b = measure_snac_safetensors_bytes(oc.snac_model_path);
		if (b > 0u)
			return b;
	}
	if (!oc.model_dir.empty()) {
		for (const char *rel : {"/snac_24khz", "/snac.safetensors"}) {
			const uint64_t b = measure_snac_safetensors_bytes(oc.model_dir + rel);
			if (b > 0u)
				return b;
		}
	}
	return kDefaultSnac24kHzBytes;
}

bool has_any_suffix(std::string_view name, const std::string_view *suffixes, size_t count)
{
	for (size_t i = 0u; i < count; ++i) {
		const std::string_view s = suffixes[i];
		if (name.size() >= s.size() &&
		    name.compare(name.size() - s.size(), s.size(), s) == 0)
			return true;
	}
	return false;
}

bool is_routed_expert_tensor_name(std::string_view name)
{
	static constexpr std::string_view kSuffixes[] = {
		".ffn_gate_exps.weight",  ".ffn_up_exps.weight", ".ffn_gate_up_exps.weight",
		".ffn_down_exps.weight",  ".ffn_gate_exps.bias", ".ffn_up_exps.bias",
		".ffn_gate_up_exps.bias", ".ffn_down_exps.bias",
	};
	return has_any_suffix(name, kSuffixes, sizeof(kSuffixes) / sizeof(kSuffixes[0]));
}

/*
 * In ExpertSplit, both primary and experts_only worker upload ffn_latent_down.{weight,bias}
 * and ffn_latent_up.weight in full, while ffn_latent_up.bias is primary-only.
 */
bool is_replicated_latent_expert_tensor_name(std::string_view name)
{
	static constexpr std::string_view kSuffixes[] = {
		".ffn_latent_down.weight",
		".ffn_latent_down.bias",
		".ffn_latent_up.weight",
	};
	return has_any_suffix(name, kSuffixes, sizeof(kSuffixes) / sizeof(kSuffixes[0]));
}

bool parse_blk_layer_idx(std::string_view name, uint32_t n_layers, uint32_t &out_layer)
{
	if (name.size() <= 4u || name.compare(0u, 4u, "blk.") != 0)
		return false;
	size_t pos = 4u;
	uint32_t val = 0u;
	bool any = false;
	while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
		any = true;
		val = val * 10u + static_cast<uint32_t>(name[pos] - '0');
		if (val >= n_layers)
			return false;
		++pos;
	}
	if (!any || pos >= name.size() || name[pos] != '.')
		return false;
	out_layer = val;
	return true;
}

/* Allocator slack plus activation scratch of one backend holding a model of `cfg`. */
uint64_t runtime_overhead_bytes(const ModelConfig &cfg)
{
	if (cfg.arch == ArchKind::Qwen3Tts) {
		const Qwen3TtsConfig &tc = cfg.tts;
		const uint64_t talker_cap = std::min<uint64_t>(
			std::max<uint32_t>(tc.max_position_embeddings, 1024u), 4096ull);
		const uint64_t talker_kv = 2ull * static_cast<uint64_t>(tc.num_hidden_layers) *
		                           talker_cap *
		                           static_cast<uint64_t>(tc.num_key_value_heads) *
		                           static_cast<uint64_t>(tc.head_dim) * sizeof(float);
		const uint64_t cp_kv = 2ull * static_cast<uint64_t>(tc.cp_num_hidden_layers) *
		                       64ull * static_cast<uint64_t>(tc.cp_num_key_value_heads) *
		                       static_cast<uint64_t>(tc.cp_head_dim) * sizeof(float);
		/* Peak 12 Hz Speech Tokenizer Decoder scratch for 152 frames (128 chunk + 24 ctx). */
		uint64_t cur_t = 152ull;
		uint64_t peak_elems = cur_t * static_cast<uint64_t>(tc.dec_latent_dim) * 4ull;
		for (uint32_t r : tc.dec_upsampling_ratios) {
			cur_t *= std::max<uint32_t>(r, 1u);
			const uint64_t e = cur_t * static_cast<uint64_t>(tc.dec_latent_dim) * 4ull;
			if (e > peak_elems)
				peak_elems = e;
		}
		uint64_t cur_c = tc.dec_decoder_dim;
		if (cur_t * cur_c > peak_elems)
			peak_elems = cur_t * cur_c;
		for (uint32_t r : tc.dec_upsample_rates) {
			cur_t *= std::max<uint32_t>(r, 1u);
			cur_c = std::max<uint64_t>(1ull, cur_c / 2ull);
			const uint64_t e = cur_t * cur_c;
			if (e > peak_elems)
				peak_elems = e;
		}
		const uint64_t dec_scratch = 3ull * peak_elems * sizeof(float);
		const uint64_t clone_scratch = tc.is_base() ? (64ull * fit_detail::kMiB) : 0ull;
		return 128ull * fit_detail::kMiB + talker_kv + cp_kv + dec_scratch + clone_scratch;
	}
	if (cfg.arch == ArchKind::Kokoro) {
		const KokoroConfig &kc = cfg.kokoro;
		const uint64_t seq = std::min<uint64_t>(
			std::max<uint32_t>(kc.plbert.max_position_embeddings, 64u), 512u);
		const uint64_t bert_w =
			std::max<uint64_t>(kc.plbert.hidden_size, kc.plbert.intermediate_size);
		const uint64_t bert_scratch = seq * bert_w * 2ull * sizeof(float);
		const uint64_t up0 =
			kc.istftnet.upsample_rates.empty() ? 1u : kc.istftnet.upsample_rates[0];
		const uint64_t up_ch =
			std::max<uint64_t>(kc.istftnet.upsample_initial_channel / 2u, 32u);
		const uint64_t istft_scratch = std::min<uint64_t>(
			24ull * fit_detail::kMiB, seq * 3ull * up0 * up_ch * sizeof(float) / 4ull);
		return 16ull * fit_detail::kMiB + bert_scratch + istft_scratch;
	}
	if (cfg.is_whisper()) {
		const WhisperConfig &wc = cfg.whisper;
		const uint64_t cross_kv = 2ull * static_cast<uint64_t>(wc.decoder_layers) *
		                          static_cast<uint64_t>(wc.max_source_positions) *
		                          static_cast<uint64_t>(wc.d_model) * sizeof(float);
		const uint64_t self_kv = 2ull * static_cast<uint64_t>(wc.decoder_layers) *
		                         static_cast<uint64_t>(wc.max_target_positions) *
		                         static_cast<uint64_t>(wc.d_model) * sizeof(float);
		const uint64_t peak_w = std::max<uint64_t>(4ull * wc.d_model, wc.encoder_ffn_dim);
		const uint64_t scratch = 3ull * static_cast<uint64_t>(wc.max_source_positions) *
		                         peak_w * sizeof(float);
		return 128ull * fit_detail::kMiB + cross_kv + self_kv + scratch;
	}
	if (cfg.is_parakeet()) {
		const ParakeetConfig &pc = cfg.parakeet;
		const uint64_t chunk_frames =
			std::min<uint64_t>(std::max<uint32_t>(pc.pos_emb_max_len, 375u), 512ull);
		const uint64_t lstm_state = 2ull * static_cast<uint64_t>(pc.pred_rnn_layers) *
		                            static_cast<uint64_t>(pc.pred_hidden) * sizeof(float);
		const uint64_t scratch =
			4ull * chunk_frames * static_cast<uint64_t>(pc.d_ff()) * sizeof(float);
		return 128ull * fit_detail::kMiB + lstm_state + scratch;
	}
	if (cfg.is_bidirectional()) {
		const uint64_t seq =
			std::min<uint64_t>(std::max<uint32_t>(cfg.max_seq_len, 512u), 8192u);
		const uint64_t act_scratch =
			seq * static_cast<uint64_t>(std::max<uint32_t>(cfg.d_model, 256u)) * 32ull;
		return 128ull * fit_detail::kMiB + act_scratch;
	}
	EngineOptions opts{};
	const uint32_t ctx_len =
		cfg.max_seq_len > 0u ? std::min(cfg.max_seq_len, fit_detail::kDefaultAutoContextCap)
				     : 4096u;
	const uint64_t scratch = estimate_partition_scratch_bytes(cfg, opts, /*experts_only=*/false,
	                                                          /*has_head=*/true, ctx_len);
	const uint64_t snac_scratch =
		(cfg.arch == ArchKind::OrpheusTts) ? (8ull * fit_detail::kMiB) : 0ull;
	return scratch + snac_scratch;
}

} /* namespace */

int inspect_model_footprint_store(const ModelStore &store, const ModelConfig &cfg, KvCacheType kv_k,
                                  KvCacheType kv_v, ModelFootprint &out,
                                  RecurrentStateFormat live_state_format)
{
	if (!kv_type_is_valid(kv_k) || !kv_type_is_valid(kv_v) ||
	    !recurrent_state_format_is_valid_live(live_state_format))
		return -EINVAL;
	out = ModelFootprint{};
	out.arch = cfg.arch;
	out.is_moe = cfg.n_experts > 0u;
	out.moe_cache_supported = !cfg.is_inkling2() && !cfg.has_mhc() && !cfg.is_glm5() &&
	                          !(cfg.uses_mla() && cfg.swiglu_limit > 0.0f) &&
	                          !ffn_activation_is_non_gated(cfg.moe_ffn_act) &&
	                          cfg.moe_latent_size == 0u;
	out.n_layers = cfg.n_layers;
	out.d_model = cfg.d_model;
	if (cfg.has_kv_sharing())
		out.max_split_layer = cfg.first_kv_producer_layer();
	out.n_experts = cfg.n_experts;
	out.n_experts_used = cfg.n_experts_used;
	out.max_model_context = cfg.max_seq_len > 0u ? cfg.max_seq_len : 4096u;
	out.per_layer_bytes.assign(cfg.n_layers, 0u);
	out.per_layer_routed_expert_bytes.assign(cfg.n_layers, 0u);
	out.per_layer_replicated_latent_bytes.assign(cfg.n_layers, 0u);

	uint64_t routed_bytes = 0u;
	uint64_t replicated_latent_bytes = 0u;
	uint64_t total_bytes = 0u;
	uint64_t vision_bytes = 0u;
	uint64_t audio_vlm_bytes = 0u;
	std::map<std::string, uint64_t> format_bytes;
	const bool want_mhc = cfg.has_mhc();
	if (cfg.uses_mla()) {
		const MlaParams &mp = cfg.mla;
		out.mla_kvb_dense_f16_bytes =
			static_cast<uint64_t>(cfg.n_heads) *
			(static_cast<uint64_t>(mp.qk_nope_head_dim) + mp.v_head_dim) *
			mp.kv_lora_rank * sizeof(uint16_t);
		out.per_layer_mla_kvb_stored_bytes.assign(cfg.n_layers, 0u);
	}

	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (is_vision_canonical_name(name)) {
			/* Tower weights run as FP16 (1D biases/norms F32); tallied apart from the text decoder. */
			vision_bytes += tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
			return;
		}
		if (is_audio_vlm_canonical_name(name)) {
			audio_vlm_bytes += tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
			return;
		}
		/* Gemma 4 token PLE table stays host-mmap and is never uploaded to GPU VRAM. */
		if (name == "per_layer_token_embd.weight")
			return;
		uint64_t tb = tv.total_nbytes();
		if (cfg.is_whisper() || cfg.is_parakeet() || cfg.arch == ArchKind::Qwen3Tts)
			tb = tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
		else if (cfg.arch == ArchKind::Kokoro)
			tb = tv.nelements() * sizeof(float);
		total_bytes += tb;
		if (name == "token_embd.weight") {
			out.token_embd_bytes += tb;
		} else if (name == "output.weight") {
			out.has_output_weight = true;
			out.head_weight_bytes += tb;
		} else if (name == "output_norm.weight" ||
		           (cfg.is_lfm2() && name == "token_embd_norm.weight") ||
		           (cfg.is_inkling2() && name == "output_res_query.weight")) {
			out.head_weight_bytes += tb;
		} else if (want_mhc && (name.compare(0u, 10u, "output_hc_") == 0 ||
		                        name.compare(0u, 8u, "hc_head_") == 0)) {
			out.head_weight_bytes += tb;
		}
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		const QuantCpuOps *ops = find_quant_cpu_ops(wb.format);
		if (ops && ops->name)
			format_bytes[ops->name] += tv.total_nbytes();
		const bool is_routed = is_routed_expert_tensor_name(name);
		const bool is_rep_latent = is_replicated_latent_expert_tensor_name(name);
		uint32_t layer_idx = 0u;
		if (parse_blk_layer_idx(name, cfg.n_layers, layer_idx)) {
			out.per_layer_bytes[layer_idx] += tb;
			if (is_routed) {
				/* Only trunk layers [0, n_layers) are split/cached; embedded MTP layers stay 100% resident. */
				routed_bytes += tb;
				out.per_layer_routed_expert_bytes[layer_idx] += tb;
			}
			if (is_rep_latent) {
				replicated_latent_bytes += tb;
				out.per_layer_replicated_latent_bytes[layer_idx] += tb;
			}
			if (cfg.uses_mla() && layer_kind_has_kv(cfg.layer_kind(layer_idx))) {
				const std::string pfx = "blk." + std::to_string(layer_idx) + ".";
				if (name == pfx + "attn_kv_b.weight" ||
				    name == pfx + "attn_k_b.weight" ||
				    name == pfx + "attn_v_b.weight") {
					out.per_layer_mla_kvb_stored_bytes[layer_idx] += tb;
				}
			}
		}
	});
	if (cfg.uses_mla()) {
		for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
			if (!layer_kind_has_kv(cfg.layer_kind(l)))
				continue;
			const std::string pfx = "blk." + std::to_string(l) + ".";
			const bool has_kvb =
				store.find_tensor(pfx + "attn_kv_b.weight") != nullptr ||
				(store.find_tensor(pfx + "attn_k_b.weight") != nullptr &&
			         store.find_tensor(pfx + "attn_v_b.weight") != nullptr);
			if (!has_kvb)
				out.per_layer_mla_kvb_stored_bytes[l] = 0u;
		}
	}
	uint32_t moe_layers = 0u;
	for (uint64_t b : out.per_layer_routed_expert_bytes) {
		if (b > 0u)
			++moe_layers;
	}
	out.moe_layer_count = moe_layers;

	std::string dominant_fmt = "unknown";
	uint64_t dominant_bytes = 0u;
	for (const auto &kv : format_bytes) {
		if (kv.second > dominant_bytes) {
			dominant_bytes = kv.second;
			dominant_fmt = kv.first;
		}
	}
	out.weight_format_label = std::move(dominant_fmt);
	if (const auto *isq_store = dynamic_cast<const IsqModelStore *>(&store);
	    isq_store && isq_store->quantized_tensor_count() > 0u) {
		out.weight_format_label +=
			std::string(" (ISQ ") + isq_scheme_name(isq_store->scheme()) + ")";
	}
	if (cfg.arch == ArchKind::Qwen3Tts && !cfg.tts.speech_tokenizer_dir.empty()) {
		SafetensorsHfArchive dec_arch;
		if (dec_arch.open_weights_only(cfg.tts.speech_tokenizer_dir) == 0) {
			for (const auto &kv : dec_arch.raw_tensors()) {
				uint64_t elems = 1u;
				bool overflow = false;
				for (uint64_t d : kv.second.shape) {
					if (__builtin_mul_overflow(elems, d, &elems)) {
						overflow = true;
						break;
					}
				}
				uint64_t tbytes = 0u;
				if (!overflow &&
				    !__builtin_mul_overflow(
					    elems, static_cast<uint64_t>(sizeof(float)), &tbytes)) {
					uint64_t sum = 0u;
					if (!__builtin_add_overflow(total_bytes, tbytes, &sum))
						total_bytes = sum;
					else
						total_bytes = std::numeric_limits<uint64_t>::max();
				}
			}
		} else {
			const std::string dec_path =
				cfg.tts.speech_tokenizer_dir + "/model.safetensors";
			struct stat st;
			std::memset(&st, 0, sizeof(st));
			if (::stat(dec_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
			    st.st_size > 0)
				total_bytes += static_cast<uint64_t>(st.st_size);
		}
	}
	if (cfg.arch == ArchKind::OrpheusTts) {
		const uint64_t snac_bytes = probe_orpheus_snac_bytes(cfg.orpheus);
		uint64_t sum = 0u;
		if (!__builtin_add_overflow(total_bytes, snac_bytes, &sum))
			total_bytes = sum;
		else
			total_bytes = std::numeric_limits<uint64_t>::max();
	}
	out.total_weight_bytes = total_bytes;
	out.routed_expert_bytes = routed_bytes;
	out.replicated_latent_bytes = replicated_latent_bytes;
	out.shared_trunk_bytes = fit_detail::sat_sub(total_bytes, routed_bytes);
	out.has_vision = store.has_vision_weights();
	if (out.has_vision) {
		uint64_t scratch_bytes = 128ull * 1024ull * 1024ull;
		VisionConfig vcfg{};
		if (store.parse_vision_config(vcfg, nullptr) == 0 &&
		    (vcfg.arch == VisionArch::Gemma4 || vcfg.arch == VisionArch::Llama4))
			scratch_bytes = 256ull * 1024ull * 1024ull;
		out.vision_bytes = vision_bytes + scratch_bytes;
	}
	if (cfg.has_audio_vlm() && audio_vlm_bytes > 0u) {
		out.audio_vlm_bytes = audio_vlm_bytes + 64ull * 1024ull * 1024ull;
		out.has_audio_vlm = true;
	}

	out.task = cfg.encoder.task;
	out.bidirectional = cfg.is_bidirectional();
	if (cfg.is_whisper()) {
		const WhisperConfig &wc = cfg.whisper;
		out.n_layers = wc.encoder_layers + wc.decoder_layers;
		out.max_model_context =
			wc.max_target_positions > 0u ? wc.max_target_positions : 448u;
	} else if (cfg.is_parakeet()) {
		const ParakeetConfig &pc = cfg.parakeet;
		out.n_layers = pc.n_layers;
		out.max_model_context = pc.pos_emb_max_len > 0u ? pc.pos_emb_max_len : 5000u;
	} else if (cfg.arch == ArchKind::Qwen3Tts) {
		const Qwen3TtsConfig &tc = cfg.tts;
		out.n_layers = tc.num_hidden_layers;
		out.max_model_context =
			tc.max_position_embeddings > 0u ? tc.max_position_embeddings : 32768u;
	} else if (cfg.arch == ArchKind::Kokoro) {
		out.n_layers = cfg.n_layers;
		out.max_model_context = cfg.kokoro.plbert.max_position_embeddings;
	}

	out.has_state_cfg = true;
	out.state_cfg = cfg;
	out.state_kv_type_k = kv_k;
	out.state_kv_type_v = kv_v;
	out.state_live_format = live_state_format;

	const PartitionStateEstimate full_est = estimate_partition_state_bytes(
		cfg, 0u, cfg.n_layers, out.max_model_context, kDefaultPrefillChunk,
		/*n_slots=*/1u, /*recurrent_slots=*/1u, /*hist_slots=*/0u, kv_k, kv_v,
		live_state_format);
	const uint64_t idx_per_tok = (out.max_model_context > 0u && full_est.indexer_bytes > 0u)
	                                     ? (full_est.indexer_bytes + out.max_model_context -
	                                        1ull) / out.max_model_context
	                                     : 0ull;
	out.kv_bytes_per_token = full_est.kv_bytes_per_token + idx_per_tok;
	out.recurrent_state_per_slot = full_est.fixed_swa_ring_bytes + full_est.recurrent_bytes;
	out.runtime_overhead_bytes = runtime_overhead_bytes(cfg);
	return 0;
}

int inspect_model_footprint(const std::string &model_path, KvCacheType kv_k, KvCacheType kv_v,
                            ModelFootprint &out, std::string *err,
                            RecurrentStateFormat live_state_format, const IsqOptions &isq)
{
	std::unique_ptr<ModelStore> store;
	int rc = open_model_store(model_path, store, err, ModelStoreOpenMode::Metadata);
	if (rc != 0 || !store)
		return rc != 0 ? rc : -EIO;
	ModelConfig cfg;
	rc = store->parse_model_config(cfg, err);
	if (rc != 0)
		return rc;
	if (!isq.is_auto && isq.scheme != IsqScheme::None)
		store = wrap_model_store_isq(std::move(store), isq);
	return inspect_model_footprint_store(*store, cfg, kv_k, kv_v, out, live_state_format);
}

int inspect_mmproj_vision_bytes(const std::string &mmproj_path, uint64_t &out_bytes,
                                std::string *err)
{
	std::unique_ptr<ModelStore> store;
	int rc = open_model_store(mmproj_path, store, err);
	if (rc != 0 || !store)
		return rc != 0 ? rc : -EIO;
	if (!store->has_vision_weights()) {
		if (err)
			*err = "mmproj '" + mmproj_path + "' contains no vision weights";
		return -EINVAL;
	}
	uint64_t vision_bytes = 0u;
	store->for_each_tensor([&](const std::string &name, const TensorView &tv) {
		/* A GGUF mmproj lists its raw clip names (v.*, mm.*); the vision.* names are aliases of those. */
		if (is_vision_canonical_name(name) || name.compare(0u, 2u, "v.") == 0 ||
		    name.compare(0u, 3u, "mm.") == 0)
			vision_bytes += tv.nelements() * (tv.ndims >= 2u ? 2u : 4u);
	});
	uint64_t scratch_bytes = 128ull * 1024ull * 1024ull;
	VisionConfig vcfg{};
	if (store->parse_vision_config(vcfg, nullptr) == 0 &&
	    (vcfg.arch == VisionArch::Gemma4 || vcfg.arch == VisionArch::Llama4))
		scratch_bytes = 256ull * 1024ull * 1024ull;
	out_bytes = vision_bytes + scratch_bytes;
	return 0;
}

void apply_mmproj_footprint(ModelFootprint &fp, uint64_t external_vision_bytes)
{
	if (external_vision_bytes == 0u)
		return;
	fp.vision_bytes = external_vision_bytes;
	fp.has_vision = true;
}

int apply_mmproj_footprint(const std::string &mmproj_path, ModelFootprint &fp, std::string *err)
{
	if (mmproj_path.empty())
		return 0;
	uint64_t bytes = 0u;
	const int rc = inspect_mmproj_vision_bytes(mmproj_path, bytes, err);
	if (rc != 0)
		return rc;
	apply_mmproj_footprint(fp, bytes);
	return 0;
}

} /* namespace cinder */
