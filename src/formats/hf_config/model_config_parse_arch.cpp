/*
 * Cinder: formats/hf_config/model_config_parse_arch.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include "formats/encoder_model.h"
#include "core/glm5_model.h"
#include "core/mla_model.h"
#include <cerrno>

namespace cinder
{
using namespace cinder::hf_detail;

namespace hf_detail
{

int parse_special_arch_config(const JsonValue &config_json, const JsonValue *tc,
                              const JsonValue *rt, const std::string &mtype, ModelConfig &out_cfg,
                              bool &out_handled, std::string *err)
{
	out_handled = false;
	bool is_whisper_arch = (mtype == "whisper");
	if (!is_whisper_arch) {
		if (const JsonValue *archs = rt->find("architectures");
		    archs && archs->is_array()) {
			for (const JsonValue &a : archs->as_array()) {
				if (a.is_string() &&
				    a.as_string() == "WhisperForConditionalGeneration") {
					is_whisper_arch = true;
					break;
				}
			}
		}
		/* MLX Whisper exports may omit model_type and use n_audio_state + n_text_state + n_mels. */
		if (!is_whisper_arch && mtype.empty() && rt->find("n_mels") &&
		    rt->find("n_audio_state") && rt->find("n_text_state")) {
			is_whisper_arch = true;
		}
	}
	if (is_whisper_arch) {
		out_cfg.arch = ArchKind::Whisper;
		out_cfg.arch_name = "whisper";
		out_cfg.encoder.task = ModelTask::SpeechToText;
		WhisperConfig &w = out_cfg.whisper;
		w = WhisperConfig{};

		get_u32_any(rt, tc, "num_mel_bins", w.num_mel_bins);
		get_u32_any(rt, tc, "n_mels", w.num_mel_bins);
		get_u32_any(rt, tc, "max_source_positions", w.max_source_positions);
		get_u32_any(rt, tc, "n_audio_ctx", w.max_source_positions);
		get_u32_any(rt, tc, "max_target_positions", w.max_target_positions);
		get_u32_any(rt, tc, "n_text_ctx", w.max_target_positions);
		get_u32_any(rt, tc, "d_model", w.d_model);
		if (w.d_model == 0u)
			get_u32_any(rt, tc, "n_audio_state", w.d_model);
		if (w.d_model == 0u)
			get_u32_any(rt, tc, "n_text_state", w.d_model);
		get_u32_any(rt, tc, "encoder_layers", w.encoder_layers);
		if (w.encoder_layers == 0u)
			get_u32_any(rt, tc, "n_audio_layer", w.encoder_layers);
		get_u32_any(rt, tc, "encoder_attention_heads", w.encoder_attention_heads);
		if (w.encoder_attention_heads == 0u)
			get_u32_any(rt, tc, "n_audio_head", w.encoder_attention_heads);
		get_u32_any(rt, tc, "encoder_ffn_dim", w.encoder_ffn_dim);
		if (w.encoder_ffn_dim == 0u && w.d_model > 0u)
			w.encoder_ffn_dim = w.d_model * 4u;
		get_u32_any(rt, tc, "decoder_layers", w.decoder_layers);
		if (w.decoder_layers == 0u)
			get_u32_any(rt, tc, "n_text_layer", w.decoder_layers);
		get_u32_any(rt, tc, "decoder_attention_heads", w.decoder_attention_heads);
		if (w.decoder_attention_heads == 0u)
			get_u32_any(rt, tc, "n_text_head", w.decoder_attention_heads);
		get_u32_any(rt, tc, "decoder_ffn_dim", w.decoder_ffn_dim);
		if (w.decoder_ffn_dim == 0u && w.d_model > 0u)
			w.decoder_ffn_dim = w.d_model * 4u;
		get_u32_any(rt, tc, "vocab_size", w.vocab_size);
		if (w.vocab_size == 0u)
			get_u32_any(rt, tc, "n_vocab", w.vocab_size);

		json_i32_any(rt, tc, "bos_token_id", w.bos_token_id);
		json_i32_any(rt, tc, "eos_token_id", w.eos_token_id);
		json_i32_any(rt, tc, "decoder_start_token_id", w.decoder_start_token_id);
		json_i32_any(rt, tc, "pad_token_id", w.pad_token_id);
		if (w.vocab_size > 0u)
			w.is_multilingual = (w.vocab_size >= 51865u);
		if (const JsonValue *ml = rt->find("is_multilingual"); ml && ml->is_bool())
			w.is_multilingual = ml->as_bool();

		auto parse_i32_vec = [](const JsonValue *arr, std::vector<int32_t> &dst) {
			if (!arr || !arr->is_array())
				return;
			dst.clear();
			for (const JsonValue &v : arr->as_array()) {
				if (v.is_number())
					dst.push_back(static_cast<int32_t>(v.as_int(0)));
			}
		};
		parse_i32_vec(rt->find("suppress_tokens"), w.suppress_tokens);
		parse_i32_vec(rt->find("begin_suppress_tokens"), w.begin_suppress_tokens);

		if (!w.valid()) {
			set_err(err, "incomplete or invalid Whisper config.json");
			return -EINVAL;
		}
		/* Mirror key dimensions on ModelConfig for shared telemetry/metadata. */
		out_cfg.vocab_size = w.vocab_size;
		out_cfg.d_model = w.d_model;
		out_cfg.n_layers = w.decoder_layers;
		out_cfg.n_heads = w.decoder_attention_heads;
		out_cfg.n_kv_heads = w.decoder_attention_heads;
		out_cfg.head_dim = w.decoder_head_dim();
		out_cfg.d_ff = w.decoder_ffn_dim;
		out_cfg.max_seq_len = w.max_target_positions;
		out_cfg.tied_embeddings = w.tied_embeddings;
		out_handled = true;
		return 0;
	}

	if (mtype == "qwen3_tts") {
		out_cfg.arch = ArchKind::Qwen3Tts;
		out_cfg.arch_name = "qwen3_tts";
		out_cfg.encoder.task = ModelTask::TextToSpeech;
		Qwen3TtsConfig &t = out_cfg.tts;
		t = Qwen3TtsConfig{};

		if (const JsonValue *ms = rt->find("tts_model_size"); ms && ms->is_string())
			t.model_size = ms->as_string();
		if (const JsonValue *mt = rt->find("tts_model_type"); mt && mt->is_string()) {
			const std::string mts = tts_ascii_lower(mt->as_string());
			if (mts == "voice_design")
				t.mode = Qwen3TtsMode::VoiceDesign;
			else if (mts == "base")
				t.mode = Qwen3TtsMode::Base;
			else
				t.mode = Qwen3TtsMode::CustomVoice;
		}
		json_i32_any(rt, rt, "im_start_token_id", t.im_start_token_id);
		json_i32_any(rt, rt, "im_end_token_id", t.im_end_token_id);
		json_i32_any(rt, rt, "assistant_token_id", t.assistant_token_id);
		json_i32_any(rt, rt, "tts_bos_token_id", t.tts_bos_token_id);
		json_i32_any(rt, rt, "tts_eos_token_id", t.tts_eos_token_id);
		json_i32_any(rt, rt, "tts_pad_token_id", t.tts_pad_token_id);

		const JsonValue *tk = rt->find("talker_config");
		if (!tk || !tk->is_object()) {
			set_err(err, "missing talker_config in qwen3_tts config.json");
			return -EINVAL;
		}
		get_u32_any(tk, tk, "hidden_size", t.hidden_size);
		get_u32_any(tk, tk, "text_hidden_size", t.text_hidden_size);
		get_u32_any(tk, tk, "intermediate_size", t.intermediate_size);
		get_u32_any(tk, tk, "num_hidden_layers", t.num_hidden_layers);
		get_u32_any(tk, tk, "num_attention_heads", t.num_attention_heads);
		get_u32_any(tk, tk, "num_key_value_heads", t.num_key_value_heads);
		get_u32_any(tk, tk, "head_dim", t.head_dim);
		get_u32_any(tk, tk, "vocab_size", t.vocab_size);
		get_u32_any(tk, tk, "text_vocab_size", t.text_vocab_size);
		get_u32_any(tk, tk, "max_position_embeddings", t.max_position_embeddings);
		get_u32_any(tk, tk, "num_code_groups", t.num_code_groups);
		get_f32_any(tk, tk, "rms_norm_eps", t.rms_norm_eps);
		get_f32_any(tk, tk, "rope_theta", t.rope_theta);

		if (const JsonValue *rs = tk->find("rope_scaling"); rs && rs->is_object()) {
			if (const JsonValue *iv = rs->find("interleaved"); iv && iv->is_bool())
				t.mrope_interleaved = iv->as_bool();
			if (const JsonValue *ms = rs->find("mrope_section");
			    ms && ms->is_array() && ms->as_array().size() == 3u) {
				for (size_t i = 0u; i < 3u; ++i) {
					if (ms->as_array()[i].is_number())
						t.mrope_section[i] = static_cast<uint32_t>(
							ms->as_array()[i].as_int(0));
				}
			}
		}

		json_i32_any(tk, tk, "codec_pad_id", t.codec_pad_id);
		json_i32_any(tk, tk, "codec_bos_id", t.codec_bos_id);
		json_i32_any(tk, tk, "codec_eos_token_id", t.codec_eos_token_id);
		json_i32_any(tk, tk, "codec_think_id", t.codec_think_id);
		json_i32_any(tk, tk, "codec_nothink_id", t.codec_nothink_id);
		json_i32_any(tk, tk, "codec_think_bos_id", t.codec_think_bos_id);
		json_i32_any(tk, tk, "codec_think_eos_id", t.codec_think_eos_id);

		if (const JsonValue *sp = tk->find("spk_id"); sp && sp->is_object()) {
			for (const auto &kv : sp->as_object()) {
				if (kv.second.is_number()) {
					t.spk_id[tts_ascii_lower(kv.first)] =
						static_cast<int32_t>(kv.second.as_int(-1));
				}
			}
		}
		if (const JsonValue *sd = tk->find("spk_is_dialect"); sd && sd->is_object()) {
			for (const auto &kv : sd->as_object()) {
				if (kv.second.is_string() && !kv.second.as_string().empty()) {
					t.spk_is_dialect[tts_ascii_lower(kv.first)] =
						tts_ascii_lower(kv.second.as_string());
				}
			}
		}
		if (const JsonValue *cl = tk->find("codec_language_id"); cl && cl->is_object()) {
			for (const auto &kv : cl->as_object()) {
				if (kv.second.is_number()) {
					t.codec_language_id[tts_ascii_lower(kv.first)] =
						static_cast<int32_t>(kv.second.as_int(-1));
				}
			}
		}

		if (const JsonValue *cp = tk->find("code_predictor_config");
		    cp && cp->is_object()) {
			get_u32_any(cp, cp, "hidden_size", t.cp_hidden_size);
			get_u32_any(cp, cp, "intermediate_size", t.cp_intermediate_size);
			get_u32_any(cp, cp, "num_hidden_layers", t.cp_num_hidden_layers);
			get_u32_any(cp, cp, "num_attention_heads", t.cp_num_attention_heads);
			get_u32_any(cp, cp, "num_key_value_heads", t.cp_num_key_value_heads);
			get_u32_any(cp, cp, "head_dim", t.cp_head_dim);
			get_u32_any(cp, cp, "vocab_size", t.cp_vocab_size);
			get_u32_any(cp, cp, "num_code_groups", t.num_code_groups);
			get_f32_any(cp, cp, "rms_norm_eps", t.cp_rms_norm_eps);
			get_f32_any(cp, cp, "rope_theta", t.cp_rope_theta);
		}
		t.has_small_to_mtp_projection = (t.hidden_size != t.cp_hidden_size);

		if (const JsonValue *se = rt->find("speaker_encoder_config");
		    se && se->is_object()) {
			get_u32_any(se, se, "enc_dim", t.spk_enc_dim);
			get_u32_any(se, se, "sample_rate", t.spk_sample_rate);
			get_u32_any(se, se, "mel_dim", t.spk_mel_dim);
			get_u32_any(se, se, "enc_attention_channels", t.spk_attention_channels);
			get_u32_any(se, se, "enc_res2net_scale", t.spk_res2net_scale);
			get_u32_any(se, se, "enc_se_channels", t.spk_se_channels);
			auto parse_u32_arr5 = [](const JsonValue *a, std::array<uint32_t, 5> &dst) {
				if (!a || !a->is_array() || a->as_array().size() != 5u)
					return;
				for (size_t i = 0u; i < 5u; ++i) {
					if (a->as_array()[i].is_number() &&
					    a->as_array()[i].as_int(0) > 0)
						dst[i] = static_cast<uint32_t>(
							a->as_array()[i].as_int(0));
				}
			};
			parse_u32_arr5(se->find("enc_channels"), t.spk_channels);
			parse_u32_arr5(se->find("enc_kernel_sizes"), t.spk_kernel_sizes);
			parse_u32_arr5(se->find("enc_dilations"), t.spk_dilations);
		}
		if (t.spk_enc_dim == 0u)
			t.spk_enc_dim = t.hidden_size;

		if (!t.valid()) {
			set_err(err, "incomplete or invalid qwen3_tts config.json");
			return -EINVAL;
		}
		out_cfg.vocab_size = t.vocab_size;
		out_cfg.d_model = t.hidden_size;
		out_cfg.n_layers = t.num_hidden_layers;
		out_cfg.n_heads = t.num_attention_heads;
		out_cfg.n_kv_heads = t.num_key_value_heads;
		out_cfg.head_dim = t.head_dim;
		out_cfg.d_ff = t.intermediate_size;
		out_cfg.max_seq_len = t.max_position_embeddings;
		out_cfg.tied_embeddings = false;
		out_handled = true;
		return 0;
	}

	if ((mtype.empty() || mtype == "kokoro") && rt->find("plbert") && rt->find("istftnet") &&
	    rt->find("vocab") && rt->find("n_token")) {
		out_cfg.arch = ArchKind::Kokoro;
		out_cfg.arch_name = "kokoro";
		out_cfg.encoder.task = ModelTask::TextToSpeech;
		KokoroConfig &k = out_cfg.kokoro;
		k = KokoroConfig{};

		get_u32_any(rt, rt, "dim_in", k.dim_in);
		get_u32_any(rt, rt, "hidden_dim", k.hidden_dim);
		get_u32_any(rt, rt, "max_conv_dim", k.max_conv_dim);
		get_u32_any(rt, rt, "max_dur", k.max_dur);
		get_bool_any(rt, rt, "multispeaker", k.multispeaker);
		get_u32_any(rt, rt, "n_layer", k.n_layer);
		get_u32_any(rt, rt, "n_mels", k.n_mels);
		get_u32_any(rt, rt, "n_token", k.n_token);
		get_u32_any(rt, rt, "style_dim", k.style_dim);
		get_u32_any(rt, rt, "text_encoder_kernel_size", k.text_encoder_kernel_size);

		const JsonValue *pb = rt->find("plbert");
		if (pb && pb->is_object()) {
			get_u32_any(pb, pb, "embedding_size", k.plbert.embedding_size);
			get_u32_any(pb, pb, "hidden_size", k.plbert.hidden_size);
			get_u32_any(pb, pb, "num_attention_heads", k.plbert.num_attention_heads);
			get_u32_any(pb, pb, "intermediate_size", k.plbert.intermediate_size);
			get_u32_any(pb, pb, "max_position_embeddings",
			            k.plbert.max_position_embeddings);
			get_u32_any(pb, pb, "num_hidden_layers", k.plbert.num_hidden_layers);
			get_u32_any(pb, pb, "type_vocab_size", k.plbert.type_vocab_size);
		}
		const JsonValue *ist = rt->find("istftnet");
		if (ist && ist->is_object()) {
			auto parse_u32_arr = [](const JsonValue *arr, std::vector<uint32_t> &dst) {
				if (!arr || !arr->is_array())
					return;
				dst.clear();
				for (const JsonValue &v : arr->as_array()) {
					if (v.is_number() && v.as_int(0) > 0)
						dst.push_back(static_cast<uint32_t>(v.as_int(0)));
				}
			};
			parse_u32_arr(ist->find("upsample_rates"), k.istftnet.upsample_rates);
			parse_u32_arr(ist->find("upsample_kernel_sizes"),
			              k.istftnet.upsample_kernel_sizes);
			parse_u32_arr(ist->find("resblock_kernel_sizes"),
			              k.istftnet.resblock_kernel_sizes);
			get_u32_any(ist, ist, "gen_istft_hop_size", k.istftnet.gen_istft_hop_size);
			get_u32_any(ist, ist, "gen_istft_n_fft", k.istftnet.gen_istft_n_fft);
			get_u32_any(ist, ist, "upsample_initial_channel",
			            k.istftnet.upsample_initial_channel);
			if (const JsonValue *rds = ist->find("resblock_dilation_sizes");
			    rds && rds->is_array()) {
				k.istftnet.resblock_dilation_sizes.clear();
				for (const JsonValue &row : rds->as_array()) {
					std::vector<uint32_t> drow;
					parse_u32_arr(&row, drow);
					k.istftnet.resblock_dilation_sizes.push_back(
						std::move(drow));
				}
			}
		}
		const JsonValue *vb = rt->find("vocab");
		if (vb && vb->is_object()) {
			for (const auto &kv : vb->as_object()) {
				if (kv.second.is_number()) {
					const int64_t tid = kv.second.as_int(-1);
					if (tid > 0 && tid < static_cast<int64_t>(k.n_token))
						k.vocab[kv.first] = static_cast<int32_t>(tid);
				}
			}
		}
		if (!k.valid()) {
			set_err(err, "incomplete or invalid Kokoro config.json");
			return -EINVAL;
		}
		out_cfg.vocab_size = k.n_token;
		out_cfg.d_model = k.hidden_dim;
		out_cfg.n_layers = k.plbert.num_hidden_layers;
		out_cfg.n_heads = k.plbert.num_attention_heads;
		out_cfg.n_kv_heads = k.plbert.num_attention_heads;
		out_cfg.head_dim = k.plbert.hidden_size / k.plbert.num_attention_heads;
		out_cfg.d_ff = k.plbert.intermediate_size;
		out_cfg.max_seq_len = k.plbert.max_position_embeddings;
		out_cfg.tied_embeddings = false;
		out_handled = true;
		return 0;
	}

	bool is_parakeet_arch = (mtype == "parakeet");
	if (!is_parakeet_arch) {
		const JsonValue *tgt = rt->find("target");
		if (!tgt || !tgt->is_string())
			tgt = rt->find("_target_");
		if (tgt && tgt->is_string()) {
			const std::string &ts = tgt->as_string();
			if (ts == "nemo.collections.asr.models.rnnt_bpe_models."
			          "EncDecRNNTBPEModel" ||
			    ends_with(ts, ".EncDecRNNTBPEModel")) {
				is_parakeet_arch = true;
			}
		}
	}
	if (is_parakeet_arch) {
		out_cfg.arch = ArchKind::Parakeet;
		out_cfg.arch_name = "parakeet";
		out_cfg.encoder.task = ModelTask::SpeechToText;
		ParakeetConfig &p = out_cfg.parakeet;
		p = ParakeetConfig{};

		get_u32_any(rt, rt, "sample_rate", p.mel.sample_rate);
		if (const JsonValue *pp = rt->find("preprocessor"); pp && pp->is_object()) {
			get_u32_any(pp, pp, "sample_rate", p.mel.sample_rate);
			get_u32_any(pp, pp, "features", p.mel.features);
			get_u32_any(pp, pp, "n_fft", p.mel.n_fft);
			get_f32_any(pp, pp, "window_size", p.mel.window_size_sec);
			get_f32_any(pp, pp, "window_stride", p.mel.window_stride_sec);
			if (const JsonValue *pe = pp->find("preemph"); pe && pe->is_null())
				p.mel.preemph = 0.0f;
			else
				get_f32_any(pp, pp, "preemph", p.mel.preemph);
			get_bool_any(pp, pp, "periodic_window", p.mel.periodic_window);
			get_f32_any(pp, pp, "log_zero_guard_value", p.mel.log_zero_guard_value);
			get_bool_any(pp, pp, "log", p.mel.log);
			if (const JsonValue *norm = pp->find("normalize");
			    norm && norm->is_null()) {
				p.mel.normalize_per_feature = false;
			} else if (norm && norm->is_string()) {
				const std::string &ns = norm->as_string();
				if (ns == "per_feature") {
					p.mel.normalize_per_feature = true;
				} else if (ns == "none" || ns == "NA" || ns.empty()) {
					p.mel.normalize_per_feature = false;
				} else {
					set_err(err,
					        "unsupported Parakeet preprocessor.normalize: '" +
					                ns + "'");
					return -ENOTSUP;
				}
			} else if (norm) {
				set_err(err, "invalid Parakeet preprocessor.normalize type");
				return -EINVAL;
			}
			if (const JsonValue *win = pp->find("window"); win && win->is_string()) {
				if (win->as_string() != "hann") {
					set_err(err, "unsupported Parakeet preprocessor.window: '" +
					                     win->as_string() + "'");
					return -ENOTSUP;
				}
			}
		}
		p.feat_in = p.mel.features;

		if (const JsonValue *enc = rt->find("encoder"); enc && enc->is_object()) {
			get_u32_any(enc, enc, "feat_in", p.feat_in);
			get_u32_any(enc, enc, "n_layers", p.n_layers);
			get_u32_any(enc, enc, "d_model", p.d_model);
			get_u32_any(enc, enc, "n_heads", p.n_heads);
			get_u32_any(enc, enc, "ff_expansion_factor", p.ff_expansion_factor);
			get_u32_any(enc, enc, "subsampling_factor", p.subsampling_factor);
			get_u32_any(enc, enc, "subsampling_conv_channels",
			            p.subsampling_conv_channels);
			get_u32_any(enc, enc, "conv_kernel_size", p.conv_kernel_size);
			get_u32_any(enc, enc, "pos_emb_max_len", p.pos_emb_max_len);
			get_bool_any(enc, enc, "use_bias", p.use_bias);
			get_bool_any(enc, enc, "xscaling", p.xscaling);
			if (const JsonValue *sub = enc->find("subsampling");
			    sub && sub->is_string() && sub->as_string() != "dw_striding") {
				set_err(err, "unsupported Parakeet encoder.subsampling: '" +
				                     sub->as_string() + "'");
				return -ENOTSUP;
			}
			if (const JsonValue *cn = enc->find("conv_norm_type");
			    cn && cn->is_string() && cn->as_string() != "batch_norm") {
				set_err(err, "unsupported Parakeet encoder.conv_norm_type: '" +
				                     cn->as_string() + "'");
				return -ENOTSUP;
			}
			if (const JsonValue *sa = enc->find("self_attention_model");
			    sa && sa->is_string() && sa->as_string() != "rel_pos") {
				set_err(err,
				        "unsupported Parakeet encoder.self_attention_model: '" +
				                sa->as_string() + "'");
				return -ENOTSUP;
			}
		}

		if (const JsonValue *dec = rt->find("decoder"); dec && dec->is_object()) {
			get_u32_any(dec, dec, "vocab_size", p.vocab_size);
			get_bool_any(dec, dec, "blank_as_pad", p.blank_as_pad);
			if (const JsonValue *pn = dec->find("prednet"); pn && pn->is_object()) {
				get_u32_any(pn, pn, "pred_hidden", p.pred_hidden);
				get_u32_any(pn, pn, "pred_rnn_layers", p.pred_rnn_layers);
			}
		}

		p.joint_encoder_hidden = p.d_model;
		p.joint_pred_hidden = p.pred_hidden;
		if (const JsonValue *jnt = rt->find("joint"); jnt && jnt->is_object()) {
			get_u32_any(jnt, jnt, "num_classes", p.num_classes);
			get_u32_any(jnt, jnt, "num_extra_outputs", p.num_extra_outputs);
			if (const JsonValue *jn = jnt->find("jointnet"); jn && jn->is_object()) {
				get_u32_any(jn, jn, "joint_hidden", p.joint_hidden);
				get_u32_any(jn, jn, "encoder_hidden", p.joint_encoder_hidden);
				get_u32_any(jn, jn, "pred_hidden", p.joint_pred_hidden);
				if (const JsonValue *act = jn->find("activation");
				    act && act->is_string() && act->as_string() != "relu") {
					set_err(err, "unsupported Parakeet jointnet.activation: '" +
					                     act->as_string() + "'");
					return -ENOTSUP;
				}
			}
			const JsonValue *voc = jnt->find("vocabulary");
			if (!voc) {
				if (const JsonValue *dec2 = rt->find("decoder");
				    dec2 && dec2->is_object())
					voc = dec2->find("vocabulary");
			}
			if (!voc || !voc->is_array() || voc->as_array().empty()) {
				set_err(err, "missing or invalid Parakeet vocabulary array");
				return -EINVAL;
			}
			{
				p.vocabulary.clear();
				p.vocabulary.reserve(voc->as_array().size());
				for (const JsonValue &item : voc->as_array()) {
					if (!item.is_string()) {
						set_err(err, "non-string entry in Parakeet "
						             "joint.vocabulary");
						return -EINVAL;
					}
					p.vocabulary.push_back(item.as_string());
				}
			}
		}

		if (p.vocab_size == 0u && p.num_classes > 0u)
			p.vocab_size = p.num_classes;
		if (p.num_classes == 0u && p.vocab_size > 0u)
			p.num_classes = p.vocab_size;
		p.blank_id = static_cast<int32_t>(p.vocab_size);

		const JsonValue *dur_arr = nullptr;
		if (const JsonValue *dk = rt->find("decoding"); dk && dk->is_object())
			dur_arr = dk->find("durations");
		if (!dur_arr) {
			if (const JsonValue *md = rt->find("model_defaults"); md && md->is_object())
				dur_arr = md->find("tdt_durations");
		}
		if (dur_arr) {
			if (!dur_arr->is_array() || dur_arr->as_array().empty()) {
				set_err(err, "invalid Parakeet TDT durations array");
				return -EINVAL;
			}
			p.durations.clear();
			for (const JsonValue &dv : dur_arr->as_array()) {
				if (!dv.is_int() || dv.as_int(-1) < 0 || dv.as_int(-1) > 1000) {
					set_err(err, "invalid duration entry in Parakeet config");
					return -EINVAL;
				}
				p.durations.push_back(static_cast<uint32_t>(dv.as_int(0)));
			}
			p.num_extra_outputs = static_cast<uint32_t>(p.durations.size());
		}

		if (p.vocabulary.empty() || p.vocabulary.size() != p.vocab_size) {
			set_err(err, "Parakeet vocabulary missing or length != vocab_size");
			return -EINVAL;
		}
		if (!p.valid()) {
			set_err(err, "incomplete or invalid Parakeet config.json");
			return -EINVAL;
		}
		out_cfg.vocab_size = p.vocab_size;
		out_cfg.d_model = p.d_model;
		out_cfg.n_layers = p.n_layers;
		out_cfg.n_heads = p.n_heads;
		out_cfg.n_kv_heads = p.n_heads;
		out_cfg.head_dim = p.head_dim();
		out_cfg.d_ff = p.d_ff();
		out_cfg.max_seq_len = p.pos_emb_max_len;
		out_cfg.tied_embeddings = false;
		out_handled = true;
		return 0;
	}

	bool is_bidir_gemma3 = false;
	if (mtype == "gemma3_text" || mtype == "gemma3")
		get_bool_any(tc, rt, "use_bidirectional_attention", is_bidir_gemma3);
	if (encoder_hf_model_type_supported(mtype) &&
	    ((mtype != "gemma3_text" && mtype != "gemma3") || is_bidir_gemma3)) {
		const int erc = encoder_parse_hf_config(config_json, tc, out_cfg, err);
		if (erc != 0)
			return erc;
		constexpr uint32_t kMaxEncoderLayers = 4096u;
		if (out_cfg.n_layers == 0u || out_cfg.n_layers > kMaxEncoderLayers) {
			set_err(err,
			        "invalid or excessive num_hidden_layers in encoder config.json");
			return -EINVAL;
		}
		if (out_cfg.vocab_size == 0u || out_cfg.d_model == 0u || out_cfg.n_heads == 0u ||
		    out_cfg.head_dim == 0u || out_cfg.d_ff == 0u || out_cfg.max_seq_len == 0u) {
			set_err(err, "incomplete encoder dimensions in config.json");
			return -EINVAL;
		}
		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::FullAttention);
		out_cfg.rotary_dim = out_cfg.encoder.use_rope ? out_cfg.head_dim : 0u;
		out_handled = true;
		return 0;
	}
	return 0;
}

int detect_model_arch(const JsonValue *tc, const JsonValue *rt, const std::string &mtype,
                      ModelConfig &out_cfg, std::string *err)
{

	out_cfg.arch_name = mtype;
	if (mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text")
		out_cfg.arch = ArchKind::Qwen35Moe;
	else if (mtype == "qwen3_5" || mtype == "qwen3_5_text")
		out_cfg.arch = ArchKind::Qwen35;
	else if (mtype == "qwen4exp" || mtype == "qwen4_exp" || mtype == "qwen4_moe" ||
	         mtype == "qwen4_moe_text" || mtype == "qwen3_8_next" || mtype == "qwen3_8_flash")
		out_cfg.arch = ArchKind::Qwen4Exp;
	else if (mtype == "qwen3" || mtype == "qwen3_moe")
		out_cfg.arch = ArchKind::Qwen3;
	else if (mtype == "qwen2" || mtype == "qwen2_5_omni" || mtype == "qwen2_5_omni_thinker" ||
	         mtype == "qwen2_5_omni_text")
		out_cfg.arch = ArchKind::Qwen2;
	else if (mtype == "llama")
		out_cfg.arch = ArchKind::Llama;
	else if (mtype == "mistral" || mtype == "mistral3" || mtype == "ministral" ||
	         mtype == "ministral3" || mtype == "mixtral")
		out_cfg.arch = ArchKind::Mistral;
	else if (mtype == "gemma3n" || mtype == "gemma3n_text")
		out_cfg.arch = ArchKind::Gemma3n;
	else if (mtype == "gemma" || mtype == "gemma2" || mtype == "gemma3" ||
	         mtype == "gemma3_text")
		out_cfg.arch = ArchKind::Gemma;
	else if (mtype == "phi3" || mtype == "phi4")
		out_cfg.arch = ArchKind::Phi3;
	else if (mtype == "gpt_oss")
		out_cfg.arch = ArchKind::GptOss;
	else if (mtype == "llama4" || mtype == "llama4_text")
		out_cfg.arch = ArchKind::Llama4;
	else if (mtype == "gemma4" || mtype == "gemma4_text")
		out_cfg.arch = ArchKind::Gemma4;
	else if (mtype == "minimax_m2")
		out_cfg.arch = ArchKind::MiniMaxM2;
	else if (mtype == "cohere" || mtype == "cohere2")
		out_cfg.arch = ArchKind::Cohere;
	else if (mtype == "nemotron_h")
		out_cfg.arch = ArchKind::NemotronH;
	else if (mtype == "lfm2" || mtype == "lfm2_moe")
		out_cfg.arch = ArchKind::Lfm2;
	else if (mtype == "granitemoehybrid")
		out_cfg.arch = ArchKind::GraniteHybrid;
	else if (mtype == "bamba")
		out_cfg.arch = ArchKind::Bamba;
	else if (glm5_hf_model_type_supported(mtype))
		out_cfg.arch = ArchKind::Glm5Next;
	else if (mla_hf_model_type_supported(mtype, tc, rt))
		out_cfg.arch = ArchKind::DeepSeekMla;
	else {
		set_err(err, "unsupported model_type: '" + mtype + "'");
		return -ENOTSUP;
	}
	return 0;
}

} /* namespace hf_detail */

} /* namespace cinder */
