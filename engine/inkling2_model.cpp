/*
 * Cinder engine: engine/inkling2_model.cpp
 *
 * Inkling 2 (inkling2_loop) visit schedule and checkpoint tensor resolution.
 */

#include "inkling2_model.h"

#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <string>
#include <utility>

namespace cinder {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

/*
 * Tensor resolver with a sticky first error: once a lookup fails, later calls
 * return that error without work, so the reported message and code always
 * describe the first failure.
 */
class Resolver {
public:
	Resolver(const ModelStore &store, Inkling2Weights &w, std::string *err)
		: store_(store), w_(w), err_(err)
	{
	}

	/* Matrix [in, out]. */
	int matrix(const std::string &name, uint64_t in, uint64_t out, TensorView &dst)
	{
		if (rc_ != 0)
			return rc_;
		/* Output / input scale companions are not applied to dense matrices. */
		if (has_companion(name, "scale") || has_companion(name, "input_scale"))
			return fail(-ENOTSUP, "inkling2: scaled matrix '" + name + "' is not supported");
		const TensorView *tv = find(name);
		if (!tv || materialize(*tv, dst) != 0)
			return rc_;
		if (validate_weight_matrix(&dst, in, out) != 0)
			return fail(-EINVAL, "inkling2: tensor '" + name + "' has unexpected shape or format");
		return 0;
	}

	/* Expert stack [in, out, n_exp]; per-expert output scales are read separately. */
	int experts(const std::string &name, uint64_t in, uint64_t out, uint64_t n_exp,
		    TensorView &dst)
	{
		if (rc_ != 0)
			return rc_;
		if (has_companion(name, "input_scale"))
			return fail(-ENOTSUP, "inkling2: input-scaled experts '" + name + "' are not supported");
		const TensorView *tv = find(name);
		if (!tv || materialize(*tv, dst) != 0)
			return rc_;
		if (validate_weight_expert(&dst, in, out, n_exp) != 0)
			return fail(-EINVAL, "inkling2: expert tensor '" + name + "' has unexpected shape or format");
		return 0;
	}

	/* Small dense tensor dequantized to FP32 with an exact element count. */
	int vec(const std::string &name, uint64_t n, std::vector<float> &dst, bool optional = false)
	{
		if (rc_ != 0)
			return rc_;
		if (optional && !store_.find_tensor(name))
			return 0;
		const TensorView *tv = find(name);
		TensorView m;
		if (!tv || materialize(*tv, m) != 0)
			return rc_;
		if (m.nelements() != n)
			return fail(-EINVAL, "inkling2: tensor '" + name + "' has " +
						     std::to_string(m.nelements()) + " elements, expected " +
						     std::to_string(n));
		if (load_weight_f32(&m, dst) != 0 || dst.size() != n)
			return fail(-EINVAL, "inkling2: cannot dequantize tensor '" + name + "'");
		return 0;
	}

	/* Like vec(), and additionally pins dims[0] (GGML innermost) to `ne0`. */
	int table(const std::string &name, uint64_t ne0, uint64_t ne1, std::vector<float> &dst)
	{
		if (rc_ != 0)
			return rc_;
		const TensorView *tv = store_.find_tensor(name);
		if (tv && (tv->dims[0] != ne0 || tv->nelements() != ne0 * ne1))
			return fail(-EINVAL, "inkling2: tensor '" + name + "' must be [" +
						     std::to_string(ne0) + ", " + std::to_string(ne1) + "]");
		return vec(name, ne0 * ne1, dst);
	}

private:
	int fail(int rc, const std::string &msg)
	{
		if (rc_ == 0) {
			rc_ = rc;
			set_err(err_, msg);
		}
		return rc_;
	}

	const TensorView *find(const std::string &name)
	{
		const TensorView *tv = store_.find_tensor(name);
		if (!tv)
			fail(-ENOENT, "inkling2: missing tensor '" + name + "'");
		return tv;
	}

	/* "<stem>.weight" -> does "<stem>.<suffix>" exist? */
	bool has_companion(const std::string &name, const char *suffix) const
	{
		const std::string kWeight = ".weight";
		if (name.size() <= kWeight.size() ||
		    name.compare(name.size() - kWeight.size(), kWeight.size(), kWeight) != 0)
			return false;
		return store_.find_tensor(name.substr(0, name.size() - kWeight.size()) + "." + suffix) !=
		       nullptr;
	}

	int materialize(const TensorView &tv, TensorView &dst)
	{
		dst = tv;
		std::vector<std::vector<uint8_t>> scratch;
		std::string merr;
		const int rc = store_.materialize_bundle(tv, scratch, dst.bundle, &merr);
		if (rc != 0)
			return fail(rc, "inkling2: cannot materialize '" + tv.name + "': " + merr);
		if (!scratch.empty())
			w_.plane_storage.push_back(std::move(scratch));
		return 0;
	}

	const ModelStore &store_;
	Inkling2Weights  &w_;
	std::string      *err_;
	int               rc_ = 0;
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

namespace {

uint32_t count_block_starts(uint32_t l0, uint32_t l1, uint32_t block_stride)
{
	if (block_stride == 0u || l0 >= l1)
		return 0u;
	uint32_t cnt = 0u;
	for (uint32_t l = l0; l < l1; l++) {
		if (l % block_stride == 0u)
			cnt++;
	}
	return cnt;
}

} /* anonymous namespace */

uint32_t inkling2_prelude_blocks(const ModelConfig &cfg)
{
	if (!cfg.is_inkling2())
		return 0u;
	return count_block_starts(0u, cfg.inkling2.loop_start, cfg.inkling2.attn_res_block);
}

uint32_t inkling2_core_blocks(const ModelConfig &cfg)
{
	if (!cfg.is_inkling2())
		return 0u;
	return count_block_starts(cfg.inkling2.loop_start, cfg.inkling2.loop_end,
				  cfg.inkling2.attn_res_block);
}

uint32_t inkling2_bank_blocks(const ModelConfig &cfg)
{
	const uint32_t core = inkling2_core_blocks(cfg);
	return core > 0u ? (core - 1u) : 0u;
}

uint32_t inkling2_max_blocks(const ModelConfig &cfg)
{
	if (!cfg.is_inkling2())
		return 0u;
	return count_block_starts(0u, cfg.n_layers, cfg.inkling2.attn_res_block);
}

int inkling2_expected_boundary_shape(const ModelConfig &cfg,
				     uint32_t visit_idx,
				     uint32_t &nb_out,
				     uint32_t &n_bank_out,
				     bool &has_prelude_x_out,
				     bool &has_bank_out)
{
	nb_out            = 0u;
	n_bank_out        = 0u;
	has_prelude_x_out = false;
	has_bank_out      = false;

	if (!cfg.is_inkling2() || cfg.n_layers == 0u ||
	    cfg.inkling2.attn_res_block == 0u || cfg.inkling2.loop_passes == 0u ||
	    cfg.inkling2.loop_start > cfg.inkling2.loop_end ||
	    cfg.inkling2.loop_end > cfg.n_layers)
		return -EINVAL;

	const Inkling2Params &ik  = cfg.inkling2;
	const uint32_t n_prelude  = ik.loop_start;
	const uint32_t core_len   = ik.loop_end - ik.loop_start;
	const uint32_t n_visits   = ik.n_visits(cfg.n_layers);
	if (visit_idx > n_visits)
		return -EINVAL;

	const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
	const uint32_t prelude_nb = inkling2_prelude_blocks(cfg);
	const uint32_t core_nb    = inkling2_core_blocks(cfg);

	if (visit_idx <= n_prelude) {
		nb_out = count_block_starts(0u, visit_idx, ik.attn_res_block);
	} else if (visit_idx < core_end_v) {
		const uint32_t offset = visit_idx - n_prelude;
		const uint32_t rem    = offset % core_len;
		if (rem == 0u) {
			nb_out = prelude_nb + core_nb;
		} else {
			nb_out = prelude_nb + count_block_starts(ik.loop_start,
								 ik.loop_start + rem,
								 ik.attn_res_block);
		}
	} else {
		const uint32_t coda_done = visit_idx - core_end_v;
		nb_out = prelude_nb + core_nb +
			 count_block_starts(ik.loop_end, ik.loop_end + coda_done,
					    ik.attn_res_block);
	}

	if (core_len > 0u && ik.loop_passes > 1u) {
		const uint32_t last_pass_start = n_prelude + (ik.loop_passes - 1u) * core_len;
		has_prelude_x_out = (visit_idx > n_prelude && visit_idx <= last_pass_start);
		has_bank_out      = (visit_idx > n_prelude + core_len &&
				     visit_idx < core_end_v &&
				     ((visit_idx - n_prelude) % core_len) != 0u);
		if (has_bank_out)
			n_bank_out = inkling2_bank_blocks(cfg);
	}
	return 0;
}

size_t inkling2_boundary_state_bytes(uint32_t n_tokens,
				     uint32_t d_model,
				     uint32_t nb,
				     uint32_t n_bank,
				     bool has_prelude_x,
				     bool has_bank,
				     bool wire_f32)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0u;
	if (!has_bank && n_bank != 0u)
		return 0u;
	const size_t elem_bytes = wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t n_tensors  = inkling2_boundary_tensor_count(nb, n_bank, has_prelude_x, has_bank);
	size_t nd = 0u;
	if (__builtin_mul_overflow(static_cast<size_t>(n_tokens), static_cast<size_t>(d_model), &nd))
		return 0u;
	size_t tensor_bytes = 0u;
	if (__builtin_mul_overflow(nd, elem_bytes, &tensor_bytes))
		return 0u;
	size_t payload_bytes = 0u;
	if (__builtin_mul_overflow(tensor_bytes, n_tensors, &payload_bytes))
		return 0u;
	size_t total = 0u;
	if (__builtin_add_overflow(sizeof(Inkling2BoundaryHeader), payload_bytes, &total))
		return 0u;
	return total;
}

size_t inkling2_boundary_state_bytes(const ModelConfig &cfg,
				     uint32_t n_tokens,
				     bool wire_f32)
{
	if (!cfg.is_inkling2() || cfg.n_layers == 0u || n_tokens == 0u || cfg.d_model == 0u ||
	    cfg.inkling2.attn_res_block == 0u || cfg.inkling2.loop_passes == 0u ||
	    cfg.inkling2.loop_start > cfg.inkling2.loop_end ||
	    cfg.inkling2.loop_end > cfg.n_layers)
		return 0u;
	const uint32_t prelude_nb = inkling2_prelude_blocks(cfg);
	const uint32_t core_nb    = inkling2_core_blocks(cfg);
	const uint32_t max_nb     = inkling2_max_blocks(cfg);
	const uint32_t n_bank     = inkling2_bank_blocks(cfg);
	const bool multi_pass     = (cfg.inkling2.loop_passes > 1u &&
				     cfg.inkling2.loop_start < cfg.inkling2.loop_end);

	const size_t coda_bytes = inkling2_boundary_state_bytes(
		n_tokens, cfg.d_model, max_nb, 0u, false, false, wire_f32);
	const size_t core_bytes = inkling2_boundary_state_bytes(
		n_tokens, cfg.d_model, prelude_nb + core_nb,
		multi_pass ? n_bank : 0u, multi_pass, multi_pass, wire_f32);
	if (coda_bytes == 0u || core_bytes == 0u)
		return 0u;
	return std::max(coda_bytes, core_bytes);
}

int inkling2_plan_layer_split_segments(const ModelConfig &cfg,
				       uint32_t split_layer,
				       std::vector<Inkling2VisitSegment> &out)
{
	out.clear();
	if (!cfg.is_inkling2() || cfg.n_layers < 2u ||
	    split_layer == 0u || split_layer >= cfg.n_layers)
		return -EINVAL;
	const Inkling2Params &ik = cfg.inkling2;
	if (ik.loop_passes == 0u || ik.loop_start > ik.loop_end || ik.loop_end > cfg.n_layers)
		return -EINVAL;

	const std::vector<Inkling2Visit> sched = inkling2_visit_schedule(cfg);
	if (sched.empty())
		return -EINVAL;

	uint32_t seg_start = 0u;
	uint32_t seg_owner = (sched[0].layer < split_layer) ? 0u : 1u;
	for (uint32_t v = 1u; v < static_cast<uint32_t>(sched.size()); v++) {
		const uint32_t owner = (sched[v].layer < split_layer) ? 0u : 1u;
		if (owner != seg_owner) {
			out.push_back(Inkling2VisitSegment{seg_start, v, seg_owner});
			seg_start = v;
			seg_owner = owner;
		}
	}
	out.push_back(Inkling2VisitSegment{seg_start, static_cast<uint32_t>(sched.size()), seg_owner});
	return 0;
}

int resolve_inkling2_weights_slice(const ModelStore &store,
				   const ModelConfig &cfg,
				   const Inkling2LoadPlan &plan,
				   Inkling2Weights &out,
				   std::string *err)
{
	out = Inkling2Weights{};
	if (!cfg.is_inkling2() || cfg.n_layers == 0u ||
	    cfg.inkling2.swa_layers.size() != cfg.n_layers) {
		set_err(err, "inkling2: configuration is not an inkling2_loop model");
		return -EINVAL;
	}

	const uint32_t l0 = plan.layer_start;
	const uint32_t l1 = (plan.layer_end == 0xFFFFFFFFu) ? cfg.n_layers : plan.layer_end;
	if (l0 > l1 || l1 > cfg.n_layers) {
		set_err(err, "inkling2: invalid layer range");
		return -EINVAL;
	}
	if (plan.experts_only && (plan.load_embed || plan.load_head)) {
		set_err(err, "inkling2: experts_only load cannot request embed or head");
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

	if (plan.load_embed && !plan.experts_only) {
		chk(r.matrix("token_embd.weight", d, ik.vocab_padded, out.token_embd));
		chk(r.vec("token_embd_norm.weight", d, out.token_embd_norm));
	}
	if (plan.load_head && !plan.experts_only) {
		chk(r.matrix("output.weight", d, ik.vocab_padded, out.lm_head));
		chk(r.vec("output_norm.weight", d, out.output_norm));
		chk(r.vec("output_res_query.weight", d, out.output_res_query));
	}
	if (rc != 0) {
		out = Inkling2Weights{};
		return rc;
	}

	out.layers.resize(cfg.n_layers);
	for (uint32_t l = l0; l < l1 && rc == 0; l++) {
		Inkling2LayerWeights &lw = out.layers[l];
		const std::string b = "blk." + std::to_string(l) + ".";
		lw.swa        = ik.is_swa(l);
		lw.rel_extent = lw.swa ? ik.sliding_window : ik.rel_extent;
		lw.has_loop   = (l >= ik.loop_start && l < ik.loop_end);

		if (!plan.experts_only) {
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
		}

		chk(r.experts(b + "ffn_gate_up_exps.weight", d, 2u * ff, E, lw.gate_up_exps));
		chk(r.experts(b + "ffn_down_exps.weight", ff, d, E, lw.down_exps));
		chk(r.vec(b + "ffn_gate_up_exps.scale", E, lw.gate_up_scale, true));
		chk(r.vec(b + "ffn_down_exps.scale", E, lw.down_scale, true));
		if (lw.gate_up_scale.empty())
			lw.gate_up_scale.assign(E, 1.0f);
		if (lw.down_scale.empty())
			lw.down_scale.assign(E, 1.0f);

		if (!plan.experts_only && lw.has_loop) {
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

int resolve_inkling2_weights(const ModelStore &store,
			     const ModelConfig &cfg,
			     Inkling2Weights &out,
			     std::string *err)
{
	return resolve_inkling2_weights_slice(store, cfg, Inkling2LoadPlan{}, out, err);
}

} /* namespace cinder */
