#include "backend/hip_mock/hip_mock_graph_helpers.h"

#include "backend/hip_mock/hip_mock_synth_gguf.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace cinder::hip_mock_test
{

int s1b_count(const mock_hip_state *st, const char *name)
{
	int n = 0;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			n++;
	}
	return n;
}

/* Index of the first launch of `name` in stream order, or -1. */
int s1b_index(const mock_hip_state *st, const char *name)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			return i;
	}
	return -1;
}

bool s1b_geom(const mock_hip_launch_record &r, unsigned gx, unsigned gy, unsigned bx)
{
	if (r.gx == gx && r.gy == gy && r.gz == 1u && r.bx == bx && r.by == 1u && r.bz == 1u &&
	    r.shared == 0u)
		return true;
	std::fprintf(stderr,
	             "  %s: expected grid (%u,%u,1) block (%u,1,1) shared 0; launched grid "
	             "(%u,%u,%u) block (%u,%u,%u) shared %u\n",
	             r.name, gx, gy, bx, r.gx, r.gy, r.gz, r.bx, r.by, r.bz, r.shared);
	return false;
}

/* True when every launch of `name` in the log has the given geometry and there are exactly `count` of them. */
bool s1b_all_launches(const mock_hip_state *st, const char *name, int count, unsigned gx,
                      unsigned gy, unsigned bx)
{
	if (s1b_count(st, name) != count) {
		std::fprintf(stderr, "  expected %d launch(es) of %s, saw %d\n", count, name,
		             s1b_count(st, name));
		return false;
	}
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0 &&
		    !s1b_geom(st->launch_log[i], gx, gy, bx))
			return false;
	}
	return true;
}

/* Attention launches of one prefill: FlashAttention (matching head_dim, grid (n_heads, ceil(n / 64))) on every
 * full-attention layer, or exactly the scalar gqa_attention_paged kernel on each of them. */
bool s1b_attention_ok(const mock_hip_state *st, uint32_t hd, bool want_flash, int n_full_layers,
                      uint32_t n_heads, uint32_t n_tokens)
{
	int flash_total = 0;
	for (const char *n : kS1bFlashNames)
		flash_total += s1b_count(st, n);
	if (want_flash) {
		const char *want = (hd == 64u)    ? kS1bFlashNames[0]
		                   : (hd == 128u) ? kS1bFlashNames[1]
		                                  : kS1bFlashNames[2];
		if (flash_total != n_full_layers || s1b_count(st, "gqa_attention_paged") != 0 ||
		    s1b_count(st, "gqa_attention_paged_splitk") != 0) {
			std::fprintf(stderr,
			             "  expected %d FlashAttention launches only (hd=%u n=%u); "
			             "flash=%d scalar=%d splitk=%d\n",
			             n_full_layers, hd, n_tokens, flash_total,
			             s1b_count(st, "gqa_attention_paged"),
			             s1b_count(st, "gqa_attention_paged_splitk"));
			return false;
		}
		return s1b_all_launches(st, want, n_full_layers, n_heads, (n_tokens + 63u) / 64u,
		                        128u);
	}
	if (flash_total != 0 || s1b_count(st, "gqa_attention_paged") != n_full_layers) {
		std::fprintf(stderr,
		             "  expected %d scalar gqa_attention_paged launches and no "
		             "FlashAttention (hd=%u n=%u); flash=%d scalar=%d\n",
		             n_full_layers, hd, n_tokens, flash_total,
		             s1b_count(st, "gqa_attention_paged"));
		return false;
	}
	return true;
}

/* DeltaNet launches of one prefill over `n_lin_layers` linear layers: the 3-kernel Chunked WY pipeline in stream
 * order, or exactly the sequential deltanet_recurrence_norm kernel per layer. */
bool s1b_deltanet_ok(const mock_hip_state *st, bool want_chunk, int n_lin_layers, uint32_t kd,
                     uint32_t vd, uint32_t vh, uint32_t n_tokens)
{
	const char *state_name =
		(kd == 64u) ? "deltanet_chunk_state_out_k64" : "deltanet_chunk_state_out_k128";
	const char *other_name =
		(kd == 64u) ? "deltanet_chunk_state_out_k128" : "deltanet_chunk_state_out_k64";
	if (!want_chunk) {
		if (s1b_count(st, "deltanet_recurrence_norm") != n_lin_layers ||
		    s1b_count(st, "deltanet_chunk_wy_prep") != 0 ||
		    s1b_count(st, state_name) != 0 || s1b_count(st, other_name) != 0 ||
		    s1b_count(st, "deltanet_rms_norm_gate") != 0) {
			std::fprintf(stderr,
			             "  expected %d sequential deltanet_recurrence_norm launches "
			             "and no chunk kernels (n=%u)\n",
			             n_lin_layers, n_tokens);
			return false;
		}
		return true;
	}
	if (s1b_count(st, "deltanet_recurrence_norm") != 0 || s1b_count(st, other_name) != 0) {
		std::fprintf(stderr,
		             "  chunk path must not launch deltanet_recurrence_norm / the other "
		             "state kernel (n=%u)\n",
		             n_tokens);
		return false;
	}
	const unsigned n_chunks = (n_tokens + 31u) / 32u;
	if (!s1b_all_launches(st, "deltanet_chunk_wy_prep", n_lin_layers, vh, n_chunks, 128u) ||
	    !s1b_all_launches(st, state_name, n_lin_layers, vh, vd / 32u, 128u) ||
	    !s1b_all_launches(st, "deltanet_rms_norm_gate", n_lin_layers, vh, n_tokens, 128u))
		return false;
	const int a = s1b_index(st, "deltanet_chunk_wy_prep");
	const int b = s1b_index(st, state_name);
	const int c = s1b_index(st, "deltanet_rms_norm_gate");
	if (!(a >= 0 && a < b && b < c)) {
		std::fprintf(stderr,
		             "  chunk kernels out of stream order: wy_prep=%d state_out=%d "
		             "rms_norm_gate=%d\n",
		             a, b, c);
		return false;
	}
	return true;
}

ScopedGraphEnv::ScopedGraphEnv(const char *value)
{
	if (const char *old = std::getenv(kHipGraphDisableEnv)) {
		had = true;
		saved = old;
	}
	set(value);
}

ScopedGraphEnv::~ScopedGraphEnv()
{
	set(had ? saved.c_str() : nullptr);
}

void ScopedGraphEnv::set(const char *value)
{
	if (value)
		::setenv(kHipGraphDisableEnv, value, 1);
	else
		::unsetenv(kHipGraphDisableEnv);
}

bool GraphStepRig::init(void *mock)
{
	launch = reinterpret_cast<HipLaunchFn>(dlsym(mock, "hipModuleLaunchKernel"));
	auto get_fn = reinterpret_cast<HipGetFunctionFn>(dlsym(mock, "hipModuleGetFunction"));
	runs = 0;
	return launch && get_fn &&
	       get_fn(&fn, reinterpret_cast<void *>(0x1000u), "graph_step_kernel") == 0;
}

std::function<int()> GraphStepRig::step(int n_kernels, uint64_t *aux, uint64_t aux_value)
{
	return [this, n_kernels, aux, aux_value]() -> int {
		runs++;
		if (aux)
			*aux = aux_value;
		for (int i = 0; i < n_kernels; i++) {
			if (launch(fn, static_cast<unsigned int>(i) + 1u, 1u, 1u, 64u, 1u, 1u, 0u,
			           stream, nullptr, nullptr) != 0)
				return -EIO;
		}
		return 0;
	};
}

bool GraphDecodeFixture::open(uint32_t head_dim, uint32_t nh, uint32_t nkv)
{
	write_minimal_qwen3_gguf(model_file, head_dim, GgmlType::F32, 32u, 64u, GgmlType::F32, 16u,
	                         nh, nkv);
	return gguf.open(model_file.path) == 0 && gguf.parse_model_config(cfg) == 0;
}

int GraphDecodeFixture::attach(ComputeBackend &hip, uint32_t max_seq, uint32_t slots)
{
	int rc = hip.load_model(gguf, cfg, 0u, cfg.n_layers, true, true);
	if (rc == 0)
		rc = hip.alloc_state_paged(KvPoolConfig{max_seq, slots, max_seq * slots,
		                                        KvCacheType::F16, KvCacheType::F16});
	return rc;
}

std::unique_ptr<ComputeBackend> GraphDecodeFixture::backend(uint32_t max_seq, uint32_t slots)
{
	auto hip = create_hip_backend(lib, hsaco);
	if (!hip || attach(*hip, max_seq, slots) != 0)
		return nullptr;
	return hip;
}

int GraphDecodeFixture::decode(ComputeBackend &hip, uint32_t slot, uint32_t pos)
{
	const int32_t tok = 3;
	std::vector<float> logits(cfg.vocab_size, 0.0f);
	int rc = hip.embed_tokens(&tok, 1u);
	if (rc == 0)
		rc = hip.run_layer_range_slot(0u, cfg.n_layers, slot, pos, 1u);
	if (rc == 0)
		rc = hip.final_norm_and_lm_head(1u, true, logits.data());
	return rc;
}

/* Signatures of the indirect decode kernels: the device pointer of the DecodeStepArgs replaces the pos / slot scalars. */
bool register_graph_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && set_signature("rope_apply_ind", "ppuuuupfu") == 0 &&
	       set_signature("q_temp_scale_ind", "ppuuufff") == 0 &&
	       set_signature("kv_cache_write_paged_ind", "ppppppuuuuuuuuuu") == 0 &&
	       set_signature("gqa_attention_paged_ind", "pppppppuuuuuuuuuuffuupuu") == 0 &&
	       set_signature("gqa_attention_paged_splitk_ind", "pppppppuuuuuuuuuuffuuu") == 0 &&
	       set_signature("gqa_attention_paged_splitk_gqa_ind", "pppppppuuuuuuuuuuffuuu") == 0 &&
	       set_signature("qsa_write_raw_k_ind", "pppuu") == 0 &&
	       set_signature("qsa_pool_keys_ind", "ppppuuuuff") == 0 &&
	       set_signature("qsa_select_blocks_ind", "ppppppuuuuuuuf") == 0 &&
	       set_signature("gqa_attention_sparse_ind", "pppppppppuuuuuuuuuuuuf") == 0 &&
	       set_signature("gqa_attention_sparse_splitk_ind", "pppppppppuuuuuuuuuuuuf") == 0;
}

bool eager_reference(GraphDecodeFixture &fx, mock_hip_state *s, void (*reset_state)(),
                     EagerReference &out)
{
	ScopedGraphEnv off("1");
	reset_state();
	auto hip = create_hip_backend(fx.lib, fx.hsaco);
	if (!hip)
		return false;
	out.created_allocs = s->active_allocs;
	if (fx.attach(*hip, 64u, 1u) != 0)
		return false;
	s->launch_log_count = 0;
	if (fx.decode(*hip, 0u, 0u) != 0)
		return false;
	out.launches = host_launches(s);
	return s->capture_begin_calls == 0;
}

} /* namespace cinder::hip_mock_test */
