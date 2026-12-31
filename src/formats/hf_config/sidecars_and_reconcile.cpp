/*
 * Cinder: formats/hf_config/sidecars_and_reconcile.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include "formats/encoder_model.h"
#include <cerrno>

namespace cinder
{
using namespace cinder::hf_detail;

void hf_reconcile_gptoss_moe_layout(
	const std::function<const TensorView *(const std::string &)> &find_tensor, ModelConfig &cfg)
{
	if (!find_tensor || cfg.arch != ArchKind::GptOss)
		return;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		const std::string pfx = "blk." + std::to_string(l) + ".";
		if (find_tensor(pfx + "ffn_gate_up_exps.weight") != nullptr) {
			cfg.moe_gate_up_interleaved = true;
			return;
		}
		if (find_tensor(pfx + "ffn_gate_exps.weight") != nullptr ||
		    find_tensor(pfx + "ffn_down_exps.weight") != nullptr) {
			cfg.moe_gate_up_interleaved = false;
			return;
		}
	}
	cfg.moe_gate_up_interleaved = false;
}

int hf_parse_whisper_sidecars(const std::string &dir_path, WhisperConfig &out_cfg, std::string *err)
{
	if (dir_path.empty())
		return 0;
	/* Optional preprocessor_config.json */
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(dir_path, "preprocessor_config.json"), raw)) {
			JsonValue pp;
			if (json_parse(raw, pp, err) != 0 || !pp.is_object()) {
				if (err && err->empty())
					*err = "invalid Whisper preprocessor_config.json";
				return -EINVAL;
			}
			uint32_t v = 0u;
			if (get_u32_any(&pp, &pp, "feature_size", v) && v > 0u)
				out_cfg.num_mel_bins = v;
			if (get_u32_any(&pp, &pp, "sampling_rate", v) && v > 0u)
				out_cfg.sample_rate = v;
			if (get_u32_any(&pp, &pp, "n_fft", v) && v > 0u)
				out_cfg.n_fft = v;
			if (get_u32_any(&pp, &pp, "hop_length", v) && v > 0u)
				out_cfg.hop_length = v;
			if (get_u32_any(&pp, &pp, "chunk_length", v) && v > 0u)
				out_cfg.chunk_length_sec = v;
		}
	}
	/* Optional generation_config.json */
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(dir_path, "generation_config.json"), raw)) {
			JsonValue gc;
			if (json_parse(raw, gc, err) != 0 || !gc.is_object()) {
				if (err && err->empty())
					*err = "invalid Whisper generation_config.json";
				return -EINVAL;
			}
			json_i32_any(&gc, &gc, "bos_token_id", out_cfg.bos_token_id);
			json_i32_any(&gc, &gc, "eos_token_id", out_cfg.eos_token_id);
			json_i32_any(&gc, &gc, "decoder_start_token_id",
			             out_cfg.decoder_start_token_id);
			json_i32_any(&gc, &gc, "pad_token_id", out_cfg.pad_token_id);
			json_i32_any(&gc, &gc, "no_timestamps_token_id",
			             out_cfg.no_timestamps_token_id);
			if (const JsonValue *ml = gc.find("is_multilingual"); ml && ml->is_bool())
				out_cfg.is_multilingual = ml->as_bool();
			auto parse_i32_vec = [](const JsonValue *arr, std::vector<int32_t> &dst) {
				if (!arr || !arr->is_array())
					return;
				dst.clear();
				for (const JsonValue &v : arr->as_array()) {
					if (v.is_number())
						dst.push_back(static_cast<int32_t>(v.as_int(0)));
				}
			};
			parse_i32_vec(gc.find("suppress_tokens"), out_cfg.suppress_tokens);
			parse_i32_vec(gc.find("begin_suppress_tokens"),
			              out_cfg.begin_suppress_tokens);
			if (const JsonValue *lm = gc.find("lang_to_id"); lm && lm->is_object()) {
				for (const auto &kv : lm->as_object()) {
					if (!kv.second.is_number())
						continue;
					std::string code = kv.first;
					if (code.size() >= 4u && code.substr(0u, 2u) == "<|" &&
					    code.substr(code.size() - 2u) == "|>") {
						code = code.substr(2u, code.size() - 4u);
					}
					if (!code.empty())
						out_cfg.lang_to_id[code] =
							static_cast<int32_t>(kv.second.as_int(-1));
				}
			}
			if (const JsonValue *tm = gc.find("task_to_id"); tm && tm->is_object()) {
				if (const JsonValue *tr = tm->find("transcribe");
				    tr && tr->is_number())
					out_cfg.transcribe_token_id =
						static_cast<int32_t>(tr->as_int(-1));
				if (const JsonValue *tl = tm->find("translate");
				    tl && tl->is_number())
					out_cfg.translate_token_id =
						static_cast<int32_t>(tl->as_int(-1));
			}
		}
	}
	if (!out_cfg.valid()) {
		set_err(err, "invalid Whisper sidecar configuration");
		return -EINVAL;
	}
	return 0;
}

int hf_parse_qwen3_tts_sidecars(const std::string &dir_path, Qwen3TtsConfig &out_cfg,
                                std::string *err)
{
	if (dir_path.empty())
		return 0;
	/* Optional generation_config.json */
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(dir_path, "generation_config.json"), raw)) {
			JsonValue gc;
			if (json_parse(raw, gc, err) != 0 || !gc.is_object()) {
				if (err && err->empty())
					*err = "invalid Qwen3-TTS generation_config.json";
				return -EINVAL;
			}
			get_f32_any(&gc, &gc, "temperature", out_cfg.default_temperature);
			get_f32_any(&gc, &gc, "top_p", out_cfg.default_top_p);
			json_i32_any(&gc, &gc, "top_k", out_cfg.default_top_k);
			get_f32_any(&gc, &gc, "repetition_penalty",
			            out_cfg.default_repetition_penalty);
			get_f32_any(&gc, &gc, "subtalker_temperature",
			            out_cfg.subtalker_temperature);
			get_f32_any(&gc, &gc, "subtalker_top_p", out_cfg.subtalker_top_p);
			json_i32_any(&gc, &gc, "subtalker_top_k", out_cfg.subtalker_top_k);
			get_u32_any(&gc, &gc, "max_new_tokens", out_cfg.default_max_new_tokens);
		}
	}
	/* Speech tokenizer config: <dir>/speech_tokenizer/config.json */
	const std::string st_dir = hf_join_path(dir_path, "speech_tokenizer");
	out_cfg.speech_tokenizer_dir = st_dir;
	{
		std::string raw;
		if (hf_read_file_string(hf_join_path(st_dir, "config.json"), raw)) {
			JsonValue sc;
			if (json_parse(raw, sc, err) != 0 || !sc.is_object()) {
				if (err && err->empty())
					*err = "invalid speech_tokenizer/config.json";
				return -EINVAL;
			}
			get_u32_any(&sc, &sc, "output_sample_rate", out_cfg.output_sample_rate);
			get_u32_any(&sc, &sc, "decode_upsample_rate", out_cfg.decode_upsample_rate);
			get_u32_any(&sc, &sc, "input_sample_rate", out_cfg.enc_input_sample_rate);
			get_u32_any(&sc, &sc, "encode_downsample_rate",
			            out_cfg.encode_downsample_rate);
			get_u32_any(&sc, &sc, "encoder_valid_num_quantizers",
			            out_cfg.enc_valid_num_quantizers);
			auto parse_u32_arr = [](const JsonValue *a, std::vector<uint32_t> &dst) {
				if (!a || !a->is_array())
					return;
				dst.clear();
				for (const JsonValue &v : a->as_array()) {
					if (v.is_number() && v.as_int(0) > 0)
						dst.push_back(static_cast<uint32_t>(v.as_int(0)));
				}
			};
			if (const JsonValue *ec = sc.find("encoder_config");
			    ec && ec->is_object()) {
				get_u32_any(ec, ec, "sampling_rate", out_cfg.enc_input_sample_rate);
				get_u32_any(ec, ec, "num_semantic_quantizers",
				            out_cfg.enc_num_semantic_quantizers);
				get_u32_any(ec, ec, "codebook_size", out_cfg.enc_codebook_size);
				get_u32_any(ec, ec, "codebook_dim", out_cfg.enc_codebook_dim);
				get_u32_any(ec, ec, "hidden_size", out_cfg.enc_hidden_size);
				get_u32_any(ec, ec, "intermediate_size",
				            out_cfg.enc_intermediate_size);
				get_u32_any(ec, ec, "num_hidden_layers",
				            out_cfg.enc_num_hidden_layers);
				get_u32_any(ec, ec, "num_attention_heads",
				            out_cfg.enc_num_attention_heads);
				get_u32_any(ec, ec, "num_key_value_heads",
				            out_cfg.enc_num_key_value_heads);
				get_u32_any(ec, ec, "head_dim", out_cfg.enc_head_dim);
				get_u32_any(ec, ec, "num_filters", out_cfg.enc_num_filters);
				get_u32_any(ec, ec, "compress", out_cfg.enc_compress);
				get_u32_any(ec, ec, "kernel_size", out_cfg.enc_kernel_size);
				get_u32_any(ec, ec, "last_kernel_size",
				            out_cfg.enc_last_kernel_size);
				get_u32_any(ec, ec, "residual_kernel_size",
				            out_cfg.enc_residual_kernel_size);
				get_u32_any(ec, ec, "sliding_window", out_cfg.enc_sliding_window);
				get_f32_any(ec, ec, "norm_eps", out_cfg.enc_norm_eps);
				get_f32_any(ec, ec, "rope_theta", out_cfg.enc_rope_theta);
				parse_u32_arr(ec->find("upsampling_ratios"),
				              out_cfg.enc_upsampling_ratios);
			}
			if (const JsonValue *dc = sc.find("decoder_config");
			    dc && dc->is_object()) {
				get_u32_any(dc, dc, "codebook_dim", out_cfg.dec_codebook_dim);
				get_u32_any(dc, dc, "codebook_size", out_cfg.dec_codebook_size);
				get_u32_any(dc, dc, "latent_dim", out_cfg.dec_latent_dim);
				get_u32_any(dc, dc, "decoder_dim", out_cfg.dec_decoder_dim);
				get_u32_any(dc, dc, "hidden_size", out_cfg.dec_hidden_size);
				get_u32_any(dc, dc, "intermediate_size",
				            out_cfg.dec_intermediate_size);
				get_u32_any(dc, dc, "num_hidden_layers",
				            out_cfg.dec_num_hidden_layers);
				get_u32_any(dc, dc, "num_attention_heads",
				            out_cfg.dec_num_attention_heads);
				get_u32_any(dc, dc, "num_key_value_heads",
				            out_cfg.dec_num_key_value_heads);
				get_u32_any(dc, dc, "head_dim", out_cfg.dec_head_dim);
				get_u32_any(dc, dc, "sliding_window", out_cfg.dec_sliding_window);
				get_f32_any(dc, dc, "rms_norm_eps", out_cfg.dec_rms_norm_eps);
				get_f32_any(dc, dc, "rope_theta", out_cfg.dec_rope_theta);
				parse_u32_arr(dc->find("upsampling_ratios"),
				              out_cfg.dec_upsampling_ratios);
				parse_u32_arr(dc->find("upsample_rates"),
				              out_cfg.dec_upsample_rates);
			}
		}
	}
	if (!out_cfg.valid()) {
		set_err(err, "invalid Qwen3-TTS sidecar configuration");
		return -EINVAL;
	}
	return 0;
}

int hf_parse_orpheus_sidecars(const std::string &dir_path, ModelConfig &out_cfg, std::string *err)
{
	(void)err;
	if (dir_path.empty() || out_cfg.arch != ArchKind::Llama || out_cfg.vocab_size < 156938u ||
	    out_cfg.vocab_size > 156960u)
		return 0;

	bool has_tok1 = false;
	bool has_tok10 = false;

	std::string tc_raw;
	if (hf_read_file_string(hf_join_path(dir_path, "tokenizer_config.json"), tc_raw) &&
	    tc_raw.find("<custom_token_1>") != std::string::npos &&
	    tc_raw.find("<custom_token_10>") != std::string::npos) {
		JsonValue tc_json;
		if (json_parse(tc_raw, tc_json, nullptr) == 0 && tc_json.is_object()) {
			if (const JsonValue *dec = tc_json.find("added_tokens_decoder");
			    dec && dec->is_object()) {
				const JsonValue *t1 = dec->find("128257");
				const JsonValue *t10 = dec->find("128266");
				if (t1 && t1->is_object()) {
					if (const JsonValue *c = t1->find("content");
					    c && c->is_string() &&
					    c->as_string() == "<custom_token_1>")
						has_tok1 = true;
				}
				if (t10 && t10->is_object()) {
					if (const JsonValue *c = t10->find("content");
					    c && c->is_string() &&
					    c->as_string() == "<custom_token_10>")
						has_tok10 = true;
				}
			}
		}
	}

	if (!has_tok1 || !has_tok10) {
		std::string tj_raw;
		if (hf_read_file_string(hf_join_path(dir_path, "tokenizer.json"), tj_raw) &&
		    tj_raw.find("<custom_token_1>") != std::string::npos &&
		    tj_raw.find("<custom_token_10>") != std::string::npos) {
			JsonValue tj_json;
			if (json_parse(tj_raw, tj_json, nullptr) == 0 && tj_json.is_object()) {
				if (const JsonValue *at = tj_json.find("added_tokens");
				    at && at->is_array()) {
					for (const JsonValue &entry : at->as_array()) {
						if (!entry.is_object())
							continue;
						const JsonValue *idv = entry.find("id");
						const JsonValue *cv = entry.find("content");
						if (!idv || !idv->is_number() || !cv ||
						    !cv->is_string())
							continue;
						const int64_t tid = idv->as_int(-1);
						if (tid == kOrpheusStartOfSpeechId &&
						    cv->as_string() == "<custom_token_1>")
							has_tok1 = true;
						else if (tid == kOrpheusFirstAudioMarkerId &&
						         cv->as_string() == "<custom_token_10>")
							has_tok10 = true;
					}
				}
			}
		}
	}

	if (!has_tok1 || !has_tok10)
		return 0;

	out_cfg.arch = ArchKind::OrpheusTts;
	out_cfg.arch_name = "orpheus_tts";
	out_cfg.encoder.task = ModelTask::TextToSpeech;
	out_cfg.orpheus = OrpheusTtsConfig{};
	out_cfg.orpheus.has_custom_token_markers = true;
	out_cfg.orpheus.model_dir = dir_path;

	std::string gc_raw;
	if (hf_read_file_string(hf_join_path(dir_path, "generation_config.json"), gc_raw)) {
		JsonValue gc;
		if (json_parse(gc_raw, gc, nullptr) == 0 && gc.is_object()) {
			get_f32_any(&gc, &gc, "temperature", out_cfg.orpheus.default_temperature);
			get_f32_any(&gc, &gc, "top_p", out_cfg.orpheus.default_top_p);
			get_f32_any(&gc, &gc, "repetition_penalty",
			            out_cfg.orpheus.default_repetition_penalty);
		}
	}
	return 0;
}

void hf_reconcile_model_config(
	const std::function<const TensorView *(const std::string &)> &find_tensor, ModelConfig &cfg)
{
	if (!find_tensor)
		return;
	if (cfg.arch == ArchKind::Whisper) {
		cfg.whisper.tied_embeddings = (find_tensor("whisper.proj_out.weight") == nullptr);
		cfg.tied_embeddings = cfg.whisper.tied_embeddings;
		return;
	}
	if (cfg.arch == ArchKind::Parakeet)
		return;
	if (cfg.arch == ArchKind::Qwen3Tts) {
		const auto *proj_t =
			find_tensor("talker.code_predictor.small_to_mtp_projection.weight");
		cfg.tts.has_small_to_mtp_projection = (proj_t != nullptr);
		return;
	}
	const bool has_output_weight = (find_tensor("output.weight") != nullptr);
	const TensorView *cls_out = find_tensor("cls.output.weight");
	const uint32_t cls_num_labels = (cls_out && cls_out->ndims >= 2u &&
	                                 cls_out->dims[1] <= std::numeric_limits<uint32_t>::max())
	                                        ? static_cast<uint32_t>(cls_out->dims[1])
	                                        : 0u;
	encoder_reconcile_post_load(cfg, has_output_weight,
	                            find_tensor("cls.pooler.weight") != nullptr,
	                            find_tensor("cls.norm.weight") != nullptr, cls_out != nullptr,
	                            cls_num_labels, find_tensor("position_embd.weight") != nullptr,
	                            find_tensor("token_type_embd.weight") != nullptr,
	                            find_tensor("token_embd_norm.weight") != nullptr);
	if (!has_output_weight && !cfg.is_encoder_only())
		cfg.tied_embeddings = true;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") !=
			    nullptr) {
				cfg.has_qk_norm = true;
				if (cfg.arch == ArchKind::Cohere)
					cfg.qk_norm_per_head_layernorm = true;
			}
			if (cfg.arch != ArchKind::Gemma4 && cfg.arch != ArchKind::Gemma3n) {
				if (const TensorView *qv = find_tensor("blk." + std::to_string(l) +
				                                       ".attn_q.weight")) {
					const uint64_t q_out = qv->dims[1];
					const uint64_t base_q = static_cast<uint64_t>(cfg.n_heads) *
					                        cfg.head_dim_for_layer(l);
					if (q_out == base_q * 2u)
						cfg.has_attn_output_gate = true;
					else if (q_out == base_q)
						cfg.has_attn_output_gate = false;
				}
			}
			break;
		}
	}
	if (cfg.n_mtp_layers > 0u) {
		const std::string mtp_pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (find_tensor(mtp_pfx + "nextn.eh_proj.weight") == nullptr)
			cfg.n_mtp_layers = 0u;
	}
	hf_reconcile_gptoss_moe_layout(find_tensor, cfg);
	/* Reconcile LFM2 dense FFN width against actual checkpoint weight shape if pre-adjusted. */
	if (cfg.is_lfm2()) {
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			if (!cfg.is_moe_layer(l)) {
				if (const TensorView *fg = find_tensor("blk." + std::to_string(l) +
				                                       ".ffn_gate.weight");
				    fg && fg->ndims >= 2u &&
				    fg->dims[1] <= std::numeric_limits<uint32_t>::max()) {
					cfg.d_ff = static_cast<uint32_t>(fg->dims[1]);
				}
				break;
			}
		}
	}

	std::vector<uint32_t> found_ple;

	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (find_tensor("blk." + std::to_string(l) + ".ple_key.weight") != nullptr)
			found_ple.push_back(l);
	}
	if (!found_ple.empty())
		cfg.ple_layers = std::move(found_ple);
	if (cfg.ple_head_dim == 0u && !cfg.has_gemma4_ple() && cfg.arch != ArchKind::Gemma4 &&
	    cfg.arch != ArchKind::Gemma3n) {
		const TensorView *pt = find_tensor("per_layer_token_embd.weight");
		if (!pt)
			pt = find_tensor("per_layer_token_embd.shard.0.weight");
		if (pt && pt->ndims >= 2u && pt->dims[0] <= std::numeric_limits<uint32_t>::max())
			cfg.ple_head_dim = static_cast<uint32_t>(pt->dims[0]);
	}
	/* encoder_reconcile_post_load already ran before tied_embeddings reconciliation above. */
}

} /* namespace cinder */
