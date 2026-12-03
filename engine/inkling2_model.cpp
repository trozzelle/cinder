/*
 * Cinder engine: engine/inkling2_model.cpp
 *
 * Inkling 2 (inkling2_loop) visit schedule and checkpoint tensor resolution.
 */

#include "inkling2_model.h"

#include "quant_format.h"

#include <cerrno>
#include <string>
#include <utility>

namespace cinder {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

class Resolver {
public:
	Resolver(const ModelStore &store, Inkling2Weights &w, std::string *err)
		: store_(store), w_(w), err_(err)
	{
	}

	/* Matrix [in, out]; optional tensors leave `out` empty and return 0. */
	int matrix(const std::string &name, uint64_t in, uint64_t out, TensorView &dst,
		   bool optional = false)
	{
		const TensorView *tv = store_.find_tensor(name);
		if (!tv) {
			if (optional)
				return 0;
			set_err(err_, "inkling2: missing tensor '" + name + "'");
			return -ENOENT;
		}
		int rc = materialize(*tv, dst);
		if (rc != 0)
			return rc;
		rc = validate_weight_matrix(&dst, in, out);
		if (rc != 0) {
			set_err(err_, "inkling2: tensor '" + name + "' has unexpected shape or format");
			return rc;
		}
		return 0;
	}

	int experts(const std::string &name, uint64_t in, uint64_t out, uint64_t n_exp,
		    TensorView &dst)
	{
		const TensorView *tv = store_.find_tensor(name);
		if (!tv) {
			set_err(err_, "inkling2: missing tensor '" + name + "'");
			return -ENOENT;
		}
		int rc = materialize(*tv, dst);
		if (rc != 0)
			return rc;
		rc = validate_weight_expert(&dst, in, out, n_exp);
		if (rc != 0) {
			set_err(err_, "inkling2: expert tensor '" + name + "' has unexpected shape or format");
			return rc;
		}
		return 0;
	}

	/* Small dense tensor dequantized to FP32 with an exact element count. */
	int vec(const std::string &name, uint64_t n, std::vector<float> &dst, bool optional = false)
	{
		const TensorView *tv = store_.find_tensor(name);
		if (!tv) {
			if (optional)
				return 0;
			set_err(err_, "inkling2: missing tensor '" + name + "'");
			return -ENOENT;
		}
		TensorView m;
		int rc = materialize(*tv, m);
		if (rc != 0)
			return rc;
		if (m.nelements() != n) {
			set_err(err_, "inkling2: tensor '" + name + "' has " +
				     std::to_string(m.nelements()) + " elements, expected " +
				     std::to_string(n));
			return -EINVAL;
		}
		rc = load_weight_f32(&m, dst);
		if (rc != 0 || dst.size() != n) {
			set_err(err_, "inkling2: cannot dequantize tensor '" + name + "'");
			return rc != 0 ? rc : -EINVAL;
		}
		return 0;
	}

	/* Like vec(), and additionally pins dims[0] (GGML innermost) to `ne0`. */
	int table(const std::string &name, uint64_t ne0, uint64_t ne1, std::vector<float> &dst)
	{
		const TensorView *tv = store_.find_tensor(name);
		if (tv && (tv->dims[0] != ne0 || tv->nelements() != ne0 * ne1)) {
			set_err(err_, "inkling2: tensor '" + name + "' must be [" +
				     std::to_string(ne0) + ", " + std::to_string(ne1) + "]");
			return -EINVAL;
		}
		return vec(name, ne0 * ne1, dst);
	}

private:
	int materialize(const TensorView &tv, TensorView &dst)
	{
		dst = tv;
		std::vector<std::vector<uint8_t>> scratch;
		std::string merr;
		int rc = store_.materialize_bundle(tv, scratch, dst.bundle, &merr);
		if (rc != 0) {
			set_err(err_, "inkling2: cannot materialize '" + tv.name + "': " + merr);
			return rc;
		}
		if (!scratch.empty())
			w_.plane_storage.push_back(std::move(scratch));
		return 0;
	}

	const ModelStore &store_;
	Inkling2Weights  &w_;
	std::string      *err_;
};

} /* namespace */

std::vector<Inkling2Visit> inkling2_visit_schedule(const ModelConfig &cfg)
{
	const Inkling2Params &ik = cfg.inkling2;
	std::vector<Inkling2Visit> v;
	v.reserve(ik.n_visits(cfg.n_layers));
	for (uint32_t l = 0u; l < ik.loop_start; l++)
		v.push_back({l, 0u, false});
	for (uint32_t p = 0u; p < ik.loop_passes; p++) {
		for (uint32_t l = ik.loop_start; l < ik.loop_end; l++)
			v.push_back({l, p, true});
	}
	for (uint32_t l = ik.loop_end; l < cfg.n_layers; l++)
		v.push_back({l, 0u, false});
	return v;
}

int resolve_inkling2_weights(const ModelStore &store,
			     const ModelConfig &cfg,
			     Inkling2Weights &out,
			     std::string *err)
{
	out = Inkling2Weights{};
	if (!cfg.is_inkling2() || cfg.n_layers == 0u ||
	    cfg.inkling2.swa_layers.size() != cfg.n_layers) {
		set_err(err, "inkling2: configuration is not an inkling2_loop model");
		return -EINVAL;
	}

	const Inkling2Params &ik = cfg.inkling2;
	const uint64_t d      = cfg.d_model;
	const uint64_t H      = cfg.n_heads;
	const uint64_t Hkv    = cfg.n_kv_heads;
	const uint64_t hd     = cfg.head_dim;
	const uint64_t q_dim  = H * hd;
	const uint64_t kv_dim = Hkv * hd;
	const uint64_t K      = ik.shortconv_kernel;
	const uint64_t E      = cfg.n_experts;
	const uint64_t ff     = cfg.d_ff_expert;
	const uint64_t rank   = ik.loop_gate_rank;

	Resolver r(store, out, err);
	int rc = 0;
	auto chk = [&](int v) {
		if (rc == 0)
			rc = v;
		return rc == 0;
	};

	chk(r.matrix("token_embd.weight", d, ik.vocab_padded, out.token_embd));
	chk(r.vec("token_embd_norm.weight", d, out.token_embd_norm));
	chk(r.matrix("output.weight", d, ik.vocab_padded, out.lm_head));
	chk(r.vec("output_norm.weight", d, out.output_norm));
	chk(r.vec("output_res_query.weight", d, out.output_res_query));
	if (rc != 0)
		return rc;

	out.layers.resize(cfg.n_layers);
	for (uint32_t l = 0u; l < cfg.n_layers && rc == 0; l++) {
		Inkling2LayerWeights &lw = out.layers[l];
		const std::string b = "blk." + std::to_string(l) + ".";
		lw.swa        = ik.is_swa(l);
		lw.rel_extent = lw.swa ? ik.sliding_window : ik.rel_extent;
		lw.has_loop   = (l >= ik.loop_start && l < ik.loop_end);

		chk(r.matrix(b + "attn_q.weight", d, q_dim, lw.wq));
		chk(r.matrix(b + "attn_k.weight", d, kv_dim, lw.wk));
		chk(r.matrix(b + "attn_v.weight", d, kv_dim, lw.wv));
		chk(r.matrix(b + "attn_output.weight", q_dim, d, lw.wo));
		chk(r.matrix(b + "attn_gate.weight", d, q_dim, lw.wgate));
		chk(r.matrix(b + "attn_rel.weight", d, H * ik.rel_dim, lw.wrel));
		chk(r.matrix(b + "attn_sink_proj.weight", d, H, lw.wsink));
		chk(r.table(b + "attn_q_clip.weight", hd, H, lw.q_clip));
		chk(r.table(b + "attn_rel_clip.weight", ik.rel_dim, H, lw.rel_clip));
		chk(r.table(b + "attn_rel_bias.weight", ik.rel_dim, lw.rel_extent, lw.rel_bias));
		chk(r.table(b + "attn_k_conv.weight", K, kv_dim, lw.k_conv));
		chk(r.table(b + "attn_v_conv.weight", K, kv_dim, lw.v_conv));
		chk(r.table(b + "attn_post_conv.weight", K, d, lw.attn_post_conv));
		chk(r.table(b + "ffn_post_conv.weight", K, d, lw.ffn_post_conv));

		if (lw.swa) {
			chk(r.vec(b + "attn_norm.weight", d, lw.attn_norm));
		} else {
			chk(r.vec(b + "attn_q_inp_norm.weight", d, lw.q_inp_norm));
			chk(r.vec(b + "attn_k_inp_norm.weight", d, lw.k_inp_norm));
			chk(r.vec(b + "attn_v_inp_norm.weight", d, lw.v_inp_norm));
			chk(r.matrix(b + "attn_k_conv_proj.weight", d, K * Hkv, lw.k_conv_proj));
			chk(r.matrix(b + "attn_v_conv_proj.weight", d, K * Hkv, lw.v_conv_proj));
		}

		if (l > 0u) {
			lw.attn_res_nq = lw.swa ? 1u : 3u;
			chk(r.table(b + "attn_res_query.weight", d, lw.attn_res_nq, lw.attn_res_query));
		}
		chk(r.vec(b + "ffn_res_query.weight", d, lw.ffn_res_query));

		chk(r.vec(b + "ffn_norm.weight", d, lw.ffn_norm));
		chk(r.matrix(b + "ffn_gate_inp.weight", d, E, lw.router));
		chk(r.vec(b + "exp_probs_b.bias", E, lw.router_bias, true));
		if (lw.router_bias.empty())
			lw.router_bias.assign(E, 0.0f);
		chk(r.experts(b + "ffn_gate_up_exps.weight", d, 2u * ff, E, lw.gate_up_exps));
		chk(r.experts(b + "ffn_down_exps.weight", ff, d, E, lw.down_exps));
		chk(r.vec(b + "ffn_gate_up_exps.scale", E, lw.gate_up_scale, true));
		chk(r.vec(b + "ffn_down_exps.scale", E, lw.down_scale, true));
		if (lw.gate_up_scale.empty())
			lw.gate_up_scale.assign(E, 1.0f);
		if (lw.down_scale.empty())
			lw.down_scale.assign(E, 1.0f);

		if (lw.has_loop) {
			static const char *const kCtrl[kInkling2CtrlCount] = {"q", "k", "v", "ffn"};
			chk(r.table(b + "loop_msg_query.weight", d, kInkling2CtrlCount, lw.msg_query));
			for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
				const std::string cb = b + "loop_" + kCtrl[c] + "_ctrl_";
				chk(r.matrix(cb + "down.weight", 2u * d, rank, lw.ctrl_down[c]));
				chk(r.matrix(cb + "gain.weight", rank, d, lw.ctrl_gain[c]));
				chk(r.matrix(cb + "forget.weight", rank, d, lw.ctrl_forget[c]));
			}
		}
	}
	if (rc != 0)
		out = Inkling2Weights{};
	return rc;
}

} /* namespace cinder */
