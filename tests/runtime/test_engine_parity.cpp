/*
 * Cinder Stage 2b.1: tests/test_engine_parity.cpp
 *
 * Offline end-to-end numerical parity & scheduler verification comparing
 * CpuRefBackend against MetalBackend on Apple Silicon (no R9700 required):
 *
 *   1. Synthetic Qwen3 (2-layer FullAttention + QK-norm + NeoX RoPE) across
 *      ALL 7 supported GGUF quant types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K.
 *   2. Synthetic Llama (interleaved RoPE) & Qwen2 (QKV biases + invalid bias check).
 *   3. Synthetic Qwen3.5 4-layer hybrid (3 Gated DeltaNet LinearAttention +
 *      1 gated FullAttention with partial rotary_dim + tied embeddings +
 *      post_attention_norm.weight) across:
 *      - SingleCpu vs SingleMetal (exact logits < 1e-3, identical greedy tokens)
 *      - LayerSplit (wire FP16 & FP32, multi-chunk 4-slot ring, force_staged)
 *      - PrefillDecode (both directions, overlapped & chunked, force_staged)
 *      - Speculative (forced rejection + DeltaNet rollback, 100% acceptance,
 *        partial acceptance, stochastic Leviathan sampling, K==0 fallback,
 *        EOS mid-round, multi-call generate() reuse)
 *   4. Hardening & telemetry invariants (CpuRef overflow/states_ guards,
 *      Metal unaligned blit check, RunStats::decode_tok_s()).
 *
 * Pass --cpu-only for pure CPU+scheduler ASan/UBSan execution.
 */

#include "backend/common/backend.h"
#include "fit/cli_options.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "text/grammar.h"
#include "base/json.h"
#include "core/model_config.h"
#include "runtime/scheduler/scheduler.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

bool g_cpu_only = false;
bool g_try_hip = false;
bool g_require_hip = false;

static bool env_enabled(const char *name)
{
	const char *v = std::getenv(name);
	return v && v[0] && std::strcmp(v, "0") != 0;
}

struct ScopedFile {
	std::string path;
	explicit ScopedFile(std::string p) : path(std::move(p)) {}
	~ScopedFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
	ScopedFile(const ScopedFile &) = delete;
	ScopedFile &operator=(const ScopedFile &) = delete;
	ScopedFile(ScopedFile &&o) noexcept : path(std::move(o.path)) { o.path.clear(); }
};

/* Pack FP32 matrix [rows, cols] (GGML dims[0]=cols, dims[1]=rows) into any GgmlType. */
static std::vector<uint8_t> quantize_matrix(const std::vector<float> &src,
					    uint32_t cols,
					    uint32_t rows,
					    GgmlType type)
{
	size_t row_bytes = ggml_row_nbytes(type, cols);
	std::vector<uint8_t> out(row_bytes * rows, 0);

	for (uint32_t r = 0; r < rows; r++) {
		const float *row = src.data() + static_cast<size_t>(r) * cols;
		uint8_t *dst = out.data() + static_cast<size_t>(r) * row_bytes;

		switch (type) {
		case GgmlType::F32:
			std::memcpy(dst, row, cols * sizeof(float));
			break;

		case GgmlType::F16: {
			uint16_t *p = reinterpret_cast<uint16_t *>(dst);
			for (uint32_t c = 0; c < cols; c++)
				p[c] = f32_to_f16(row[c]);
			break;
		}

		case GgmlType::BF16: {
			uint16_t *p = reinterpret_cast<uint16_t *>(dst);
			for (uint32_t c = 0; c < cols; c++)
				p[c] = f32_to_bf16(row[c]);
			break;
		}

		case GgmlType::Q8_0: {
			uint32_t nb = cols / 32;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 32;
				float amax = 0.0f;
				for (int i = 0; i < 32; i++)
					amax = std::max(amax, std::fabs(x[i]));
				float d = amax / 127.0f;
				float id = d > 0.0f ? (1.0f / d) : 0.0f;
				uint8_t *blk = dst + b * 34;
				uint16_t dh = f32_to_f16(d);
				std::memcpy(blk, &dh, 2);
				for (int i = 0; i < 32; i++) {
					int q = static_cast<int>(std::lround(x[i] * id));
					q = std::max(-127, std::min(127, q));
					blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
				}
			}
			break;
		}

		case GgmlType::Q4_K: {
			uint32_t nb = cols / 256;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 256;
				uint8_t *blk = dst + b * 144;

				float sb_scale[8];
				float sb_min[8];
				float max_sc = 0.0f;
				float max_mn = 0.0f;

				for (int sb = 0; sb < 8; sb++) {
					const float *xs = x + sb * 32;
					float vmin = xs[0], vmax = xs[0];
					for (int i = 1; i < 32; i++) {
						vmin = std::min(vmin, xs[i]);
						vmax = std::max(vmax, xs[i]);
					}
					float m = vmin < 0.0f ? -vmin : 0.0f;
					float s = (vmax + m) / 15.0f;
					sb_scale[sb] = s;
					sb_min[sb]   = m;
					max_sc = std::max(max_sc, s);
					max_mn = std::max(max_mn, m);
				}

				float d    = max_sc / 63.0f;
				float dmin = max_mn / 63.0f;
				uint16_t dh    = f32_to_f16(d);
				uint16_t dminh = f32_to_f16(dmin);
				std::memcpy(blk + 0, &dh, 2);
				std::memcpy(blk + 2, &dminh, 2);

				uint8_t qsc[8], qmn[8];
				for (int sb = 0; sb < 8; sb++) {
					qsc[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, d > 0.0f ? static_cast<int>(std::lround(sb_scale[sb] / d)) : 0)));
					qmn[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, dmin > 0.0f ? static_cast<int>(std::lround(sb_min[sb] / dmin)) : 0)));
				}

				/* Pack 8 6-bit scales + 8 6-bit mins into 12 bytes matching get_scale_min_k4 */
				uint8_t *sc = blk + 4;
				std::memset(sc, 0, 12);
				for (int j = 0; j < 4; j++) {
					sc[j]     = (qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6);
					sc[j + 4] = (qmn[j] & 63) | ((qmn[j + 4] >> 4) << 6);
					sc[j + 8] = (qsc[j + 4] & 0xF) | ((qmn[j + 4] & 0xF) << 4);
				}

				uint8_t *qs = blk + 16;
				for (int j = 0; j < 4; j++) {
					float d1 = d * qsc[2 * j];
					float m1 = dmin * qmn[2 * j];
					float d2 = d * qsc[2 * j + 1];
					float m2 = dmin * qmn[2 * j + 1];
					const float *x1 = x + (2 * j) * 32;
					const float *x2 = x + (2 * j + 1) * 32;
					for (int l = 0; l < 32; l++) {
						int q1 = d1 > 0.0f ? static_cast<int>(std::lround((x1[l] + m1) / d1)) : 0;
						int q2 = d2 > 0.0f ? static_cast<int>(std::lround((x2[l] + m2) / d2)) : 0;
						q1 = std::max(0, std::min(15, q1));
						q2 = std::max(0, std::min(15, q2));
						qs[j * 32 + l] = static_cast<uint8_t>((q1 & 0xF) | ((q2 & 0xF) << 4));
					}
				}
			}
			break;
		}

		case GgmlType::Q5_K: {
			uint32_t nb = cols / 256;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 256;
				uint8_t *blk = dst + b * 176;
				std::memset(blk, 0, 176);

				float sb_scale[8];
				float sb_min[8];
				float max_sc = 0.0f;
				float max_mn = 0.0f;

				for (int sb = 0; sb < 8; sb++) {
					const float *xs = x + sb * 32;
					float vmin = xs[0], vmax = xs[0];
					for (int i = 1; i < 32; i++) {
						vmin = std::min(vmin, xs[i]);
						vmax = std::max(vmax, xs[i]);
					}
					float m = vmin < 0.0f ? -vmin : 0.0f;
					float s = (vmax + m) / 31.0f;
					sb_scale[sb] = s;
					sb_min[sb]   = m;
					max_sc = std::max(max_sc, s);
					max_mn = std::max(max_mn, m);
				}

				float d    = max_sc / 63.0f;
				float dmin = max_mn / 63.0f;
				uint16_t dh    = f32_to_f16(d);
				uint16_t dminh = f32_to_f16(dmin);
				std::memcpy(blk + 0, &dh, 2);
				std::memcpy(blk + 2, &dminh, 2);

				uint8_t qsc[8], qmn[8];
				for (int sb = 0; sb < 8; sb++) {
					qsc[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, d > 0.0f ? static_cast<int>(std::lround(sb_scale[sb] / d)) : 0)));
					qmn[sb] = static_cast<uint8_t>(
						std::min(63, std::max(0, dmin > 0.0f ? static_cast<int>(std::lround(sb_min[sb] / dmin)) : 0)));
				}

				uint8_t *sc = blk + 4;
				for (int j = 0; j < 4; j++) {
					sc[j]     = (qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6);
					sc[j + 4] = (qmn[j] & 63) | ((qmn[j + 4] >> 4) << 6);
					sc[j + 8] = (qsc[j + 4] & 0xF) | ((qmn[j + 4] & 0xF) << 4);
				}

				uint8_t *qh = blk + 16;
				uint8_t *qs = blk + 48;
				uint8_t u1 = 1u, u2 = 2u;
				for (int j = 0; j < 4; j++) {
					float d1 = d * qsc[2 * j];
					float m1 = dmin * qmn[2 * j];
					float d2 = d * qsc[2 * j + 1];
					float m2 = dmin * qmn[2 * j + 1];
					const float *x1 = x + (2 * j) * 32;
					const float *x2 = x + (2 * j + 1) * 32;
					for (int l = 0; l < 32; l++) {
						int q1 = d1 > 0.0f ? static_cast<int>(std::lround((x1[l] + m1) / d1)) : 0;
						int q2 = d2 > 0.0f ? static_cast<int>(std::lround((x2[l] + m2) / d2)) : 0;
						q1 = std::max(0, std::min(31, q1));
						q2 = std::max(0, std::min(31, q2));
						if (q1 >= 16) {
							qh[l] |= u1;
							q1 -= 16;
						}
						if (q2 >= 16) {
							qh[l] |= u2;
							q2 -= 16;
						}
						qs[j * 32 + l] = static_cast<uint8_t>((q1 & 0xF) | ((q2 & 0xF) << 4));
					}
					u1 <<= 2;
					u2 <<= 2;
				}
			}
			break;
		}

		case GgmlType::Q6_K: {
			uint32_t nb = cols / 256;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 256;
				uint8_t *blk = dst + b * 210;
				uint8_t *ql = blk;
				uint8_t *qh = blk + 128;
				int8_t  *sc = reinterpret_cast<int8_t *>(blk + 192);
				std::memset(blk, 0, 210);

				float sb_d[16];
				float max_d = 0.0f;
				for (int sb = 0; sb < 16; sb++) {
					float amax = 0.0f;
					for (int i = 0; i < 16; i++)
						amax = std::max(amax, std::fabs(x[sb * 16 + i]));
					sb_d[sb] = amax / 31.0f;
					max_d = std::max(max_d, sb_d[sb]);
				}
				float d = max_d / 127.0f;
				uint16_t dh = f32_to_f16(d);
				std::memcpy(blk + 208, &dh, 2);

				uint8_t q[256];
				for (int sb = 0; sb < 16; sb++) {
					int isc = d > 0.0f ? static_cast<int>(std::lround(sb_d[sb] / d)) : 0;
					isc = std::max(-127, std::min(127, isc));
					sc[sb] = static_cast<int8_t>(isc);
					float eff_d = d * static_cast<float>(isc);
					for (int i = 0; i < 16; i++) {
						int v = eff_d != 0.0f ? static_cast<int>(std::lround(x[sb * 16 + i] / eff_d)) : 0;
						v = std::max(-32, std::min(31, v));
						q[sb * 16 + i] = static_cast<uint8_t>(v + 32);
					}
				}

				for (int half = 0; half < 2; half++) {
					const uint8_t *qp = q + half * 128;
					uint8_t *qlp = ql + half * 64;
					uint8_t *qhp = qh + half * 32;
					for (int l = 0; l < 32; l++) {
						uint8_t q1 = qp[l + 0];
						uint8_t q2 = qp[l + 32];
						uint8_t q3 = qp[l + 64];
						uint8_t q4 = qp[l + 96];
						qlp[l +  0] = static_cast<uint8_t>((q1 & 0xF) | ((q3 & 0xF) << 4));
						qlp[l + 32] = static_cast<uint8_t>((q2 & 0xF) | ((q4 & 0xF) << 4));
						qhp[l] = static_cast<uint8_t>(
							((q1 >> 4) & 3) |
							(((q2 >> 4) & 3) << 2) |
							(((q3 >> 4) & 3) << 4) |
							(((q4 >> 4) & 3) << 6));
					}
				}
			}
			break;
		}

		case GgmlType::Q4_0: {
			uint32_t nb = cols / 32;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 32;
				float amax = 0.0f;
				for (int i = 0; i < 32; i++)
					amax = std::max(amax, std::fabs(x[i]));
				float d = amax / 7.0f;
				float id = d > 0.0f ? (1.0f / d) : 0.0f;
				uint8_t *blk = dst + b * 18;
				uint16_t dh = f32_to_f16(d);
				std::memcpy(blk, &dh, 2);
				for (int l = 0; l < 16; l++) {
					int q0 = std::max(0, std::min(15, static_cast<int>(std::lround(x[l] * id)) + 8));
					int q1 = std::max(0, std::min(15, static_cast<int>(std::lround(x[l + 16] * id)) + 8));
					blk[2 + l] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
				}
			}
			break;
		}

		case GgmlType::Q5_0: {
			uint32_t nb = cols / 32;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 32;
				float amax = 0.0f;
				for (int i = 0; i < 32; i++)
					amax = std::max(amax, std::fabs(x[i]));
				float d = amax / 15.0f;
				float id = d > 0.0f ? (1.0f / d) : 0.0f;
				uint8_t *blk = dst + b * 22;
				uint16_t dh = f32_to_f16(d);
				std::memcpy(blk, &dh, 2);
				uint32_t qh = 0;
				for (int l = 0; l < 16; l++) {
					int q0 = std::max(0, std::min(31, static_cast<int>(std::lround(x[l] * id)) + 16));
					int q1 = std::max(0, std::min(31, static_cast<int>(std::lround(x[l + 16] * id)) + 16));
					if (q0 & 16) qh |= (1u << l);
					if (q1 & 16) qh |= (1u << (l + 16));
					blk[6 + l] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
				}
				std::memcpy(blk + 2, &qh, 4);
			}
			break;
		}

		case GgmlType::Q5_1: {
			uint32_t nb = cols / 32;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 32;
				float vmin = x[0], vmax = x[0];
				for (int i = 1; i < 32; i++) {
					vmin = std::min(vmin, x[i]);
					vmax = std::max(vmax, x[i]);
				}
				float d = (vmax - vmin) / 31.0f;
				float id = d > 0.0f ? (1.0f / d) : 0.0f;
				uint8_t *blk = dst + b * 24;
				uint16_t dh = f32_to_f16(d);
				uint16_t mh = f32_to_f16(vmin);
				std::memcpy(blk + 0, &dh, 2);
				std::memcpy(blk + 2, &mh, 2);
				uint32_t qh = 0;
				for (int l = 0; l < 16; l++) {
					int q0 = std::max(0, std::min(31, static_cast<int>(std::lround((x[l] - vmin) * id))));
					int q1 = std::max(0, std::min(31, static_cast<int>(std::lround((x[l + 16] - vmin) * id))));
					if (q0 & 16) qh |= (1u << l);
					if (q1 & 16) qh |= (1u << (l + 16));
					blk[8 + l] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
				}
				std::memcpy(blk + 4, &qh, 4);
			}
			break;
		}

		case GgmlType::IQ4_NL: {
			static constexpr int8_t kvals[16] = {
				-127, -104, -83, -65, -49, -35, -22, -10,
				   1,   13,  25,  38,  53,  69,  89, 113
			};
			uint32_t nb = cols / 32;
			for (uint32_t b = 0; b < nb; b++) {
				const float *x = row + b * 32;
				float amax = 0.0f;
				for (int i = 0; i < 32; i++)
					amax = std::max(amax, std::fabs(x[i]));
				float d = amax / 127.0f;
				uint8_t *blk = dst + b * 18;
				uint16_t dh = f32_to_f16(d);
				std::memcpy(blk, &dh, 2);
				auto nearest = [&](float v) -> uint8_t {
					if (d == 0.0f) return 8;
					float best = 1e30f;
					uint8_t bi = 8;
					for (uint8_t k = 0; k < 16; k++) {
						float diff = std::fabs(v - d * static_cast<float>(kvals[k]));
						if (diff < best) { best = diff; bi = k; }
					}
					return bi;
				};
				for (int l = 0; l < 16; l++) {
					uint8_t q0 = nearest(x[l]);
					uint8_t q1 = nearest(x[l + 16]);
					blk[2 + l] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
				}
			}
			break;
		}

		default:
			std::abort();
		}
	}
	return out;
}

class SyntheticGgufWriter {
public:
	struct Kv {
		std::string key;
		GgufValType type;
		GgufValType elem_type = GgufValType::String;
		uint32_t    u32 = 0;
		float       f32 = 0.0f;
		std::string str;
		std::vector<std::string> str_arr;
		std::vector<uint32_t>    u32_arr;
		std::vector<uint64_t>    u64_arr;
	};
	struct Tensor {
		std::string name;
		GgmlType    type;
		std::vector<uint64_t> dims;
		std::vector<uint8_t>  bytes;
	};

	void add_string(const std::string &k, const std::string &v)
	{
		Kv kv;
		kv.key  = k;
		kv.type = GgufValType::String;
		kv.str  = v;
		kvs_.push_back(std::move(kv));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv kv;
		kv.key  = k;
		kv.type = GgufValType::Uint32;
		kv.u32  = v;
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv kv;
		kv.key  = k;
		kv.type = GgufValType::Float32;
		kv.f32  = v;
		kvs_.push_back(std::move(kv));
	}
	void add_string_array(const std::string &k, const std::vector<std::string> &v)
	{
		Kv kv;
		kv.key       = k;
		kv.type      = GgufValType::Array;
		kv.elem_type = GgufValType::String;
		kv.str_arr   = v;
		kvs_.push_back(std::move(kv));
	}
	void add_u32_array(const std::string &k, const std::vector<uint32_t> &v)
	{
		Kv kv;
		kv.key       = k;
		kv.type      = GgufValType::Array;
		kv.elem_type = GgufValType::Uint32;
		kv.u32_arr   = v;
		kvs_.push_back(std::move(kv));
	}
	void add_u64_array(const std::string &k, const std::vector<uint64_t> &v)
	{
		Kv kv;
		kv.key       = k;
		kv.type      = GgufValType::Array;
		kv.elem_type = GgufValType::Uint64;
		kv.u64_arr   = v;
		kvs_.push_back(std::move(kv));
	}

	void add_tensor_f32(const std::string &name,
			    const std::vector<uint64_t> &dims,
			    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.type = GgmlType::F32;
		t.dims = dims;
		t.bytes.resize(vals.size() * sizeof(float));
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
		tensors_.push_back(std::move(t));
	}

	void add_matrix_quant(const std::string &name,
			      uint32_t cols,
			      uint32_t rows,
			      GgmlType type,
			      const std::vector<float> &vals)
	{
		Tensor t;
		t.name  = name;
		t.type  = type;
		t.dims  = {cols, rows};
		t.bytes = quantize_matrix(vals, cols, rows, type);
		tensors_.push_back(std::move(t));
	}

	void add_tensor_3d_quant(const std::string &name,
				 uint32_t cols,
				 uint32_t rows,
				 uint32_t depth,
				 GgmlType type,
				 const std::vector<float> &vals)
	{
		Tensor t;
		t.name  = name;
		t.type  = type;
		t.dims  = {cols, rows, depth};
		t.bytes = quantize_matrix(vals, cols, rows * depth, type);
		tensors_.push_back(std::move(t));
	}

	bool write(const std::string &path) const
	{
		std::vector<uint8_t> buf;
		auto put_u32 = [&](uint32_t v) {
			uint8_t b[4];
			std::memcpy(b, &v, 4);
			buf.insert(buf.end(), b, b + 4);
		};
		auto put_u64 = [&](uint64_t v) {
			uint8_t b[8];
			std::memcpy(b, &v, 8);
			buf.insert(buf.end(), b, b + 8);
		};
		auto put_f32 = [&](float v) {
			uint8_t b[4];
			std::memcpy(b, &v, 4);
			buf.insert(buf.end(), b, b + 4);
		};
		auto put_str = [&](const std::string &s) {
			put_u64(s.size());
			buf.insert(buf.end(), s.begin(), s.end());
		};

		put_u32(0x46554747u); /* GGUF */
		put_u32(3u);          /* v3 */
		put_u64(tensors_.size());
		put_u64(kvs_.size());

		for (const auto &kv : kvs_) {
			put_str(kv.key);
			put_u32(static_cast<uint32_t>(kv.type));
			switch (kv.type) {
			case GgufValType::String:
				put_str(kv.str);
				break;
			case GgufValType::Uint32:
				put_u32(kv.u32);
				break;
			case GgufValType::Float32:
				put_f32(kv.f32);
				break;
			case GgufValType::Array:
				put_u32(static_cast<uint32_t>(kv.elem_type));
				if (kv.elem_type == GgufValType::String) {
					put_u64(kv.str_arr.size());
					for (const auto &s : kv.str_arr)
						put_str(s);
				} else if (kv.elem_type == GgufValType::Uint32) {
					put_u64(kv.u32_arr.size());
					for (uint32_t v : kv.u32_arr)
						put_u32(v);
				} else if (kv.elem_type == GgufValType::Uint64) {
					put_u64(kv.u64_arr.size());
					for (uint64_t v : kv.u64_arr)
						put_u64(v);
				} else {
					return false;
				}
				break;
			default:
				return false;
			}
		}

		const size_t align = 32;
		auto align_up = [&](size_t x) { return (x + align - 1) & ~(align - 1); };

		size_t rel_off = 0;
		std::vector<size_t> rel_offsets;
		for (const auto &t : tensors_) {
			rel_off = align_up(rel_off);
			rel_offsets.push_back(rel_off);
			put_str(t.name);
			put_u32(static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				put_u64(d);
			put_u32(static_cast<uint32_t>(t.type));
			put_u64(rel_off);
			rel_off += t.bytes.size();
		}

		size_t data_base = align_up(buf.size());
		buf.resize(data_base, 0);

		for (size_t i = 0; i < tensors_.size(); i++) {
			size_t target = data_base + rel_offsets[i];
			if (buf.size() < target)
				buf.resize(target, 0);
			buf.insert(buf.end(), tensors_[i].bytes.begin(), tensors_[i].bytes.end());
		}

		std::ofstream ofs(path, std::ios::binary);
		if (!ofs)
			return false;
		ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
		return ofs.good();
	}

private:
	std::vector<Kv>     kvs_;
	std::vector<Tensor> tensors_;
};

static std::string next_temp_gguf_path(const std::string &tag)
{
	static uint64_t seq = 0;
	return "/tmp/cinder_parity_" + tag + "_" + std::to_string(getpid()) + "_" +
	       std::to_string(++seq) + ".gguf";
}

static std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = dist(rng);
	return v;
}

static std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.8f, 1.2f);
	std::vector<float> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = dist(rng);
	return v;
}

static std::vector<std::string> make_vocab(uint32_t vocab_size)
{
	std::vector<std::string> tok(vocab_size);
	for (uint32_t i = 0; i < vocab_size; i++)
		tok[i] = "t" + std::to_string(i);
	tok[0] = "<|endoftext|>";
	tok[1] = "<|im_end|>";
	return tok;
}

/*
 * Byte-level vocabulary able to spell JSON, one token per byte. Ids 0 and 1 stay "<|endoftext|>" and
 * "<|im_end|>" (EOS) as in make_vocab(); the remaining ids are filler words the test grammars never need.
 */
static std::vector<std::string> make_json_vocab(uint32_t vocab_size)
{
	std::vector<std::string> tok;
	tok.reserve(vocab_size);
	tok.push_back("<|endoftext|>");
	tok.push_back("<|im_end|>");
	for (char c : std::string("{}[]\":,-._"))
		tok.emplace_back(1, c);
	for (char c = 'a'; c <= 'z'; c++)
		tok.emplace_back(1, c);
	for (char c = '0'; c <= '9'; c++)
		tok.emplace_back(1, c);
	for (size_t i = tok.size(); i < vocab_size; i++)
		tok.push_back("t" + std::to_string(i));
	tok.resize(vocab_size);
	return tok;
}

static std::string write_synthetic_qwen3(GgmlType qtype, uint32_t seed)
{
	const uint32_t vocab     = 64;
	const uint32_t n_layers  = 2;
	const uint32_t d_model   = 256;
	const uint32_t d_ff      = 256;
	const uint32_t n_heads   = 4;
	const uint32_t n_kv      = 2;
	const uint32_t head_dim  = 64;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", "qwen3");
	w.add_u32("qwen3.block_count", n_layers);
	w.add_u32("qwen3.embedding_length", d_model);
	w.add_u32("qwen3.feed_forward_length", d_ff);
	w.add_u32("qwen3.attention.head_count", n_heads);
	w.add_u32("qwen3.attention.head_count_kv", n_kv);
	w.add_u32("qwen3.attention.key_length", head_dim);
	w.add_u32("qwen3.context_length", 512);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 1000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, 0.25f));
	w.add_tensor_f32("output_norm.weight", {d_model}, norm_vec(rng, d_model));
	w.add_matrix_quant("output.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, s));

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "ffn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "attn_q_norm.weight", {head_dim}, norm_vec(rng, head_dim));
		w.add_tensor_f32(p + "attn_k_norm.weight", {head_dim}, norm_vec(rng, head_dim));

		w.add_matrix_quant(p + "attn_q.weight", d_model, n_heads * head_dim, qtype, rand_vec(rng, d_model * n_heads * head_dim, s));
		w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, qtype, rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, qtype, rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, qtype, rand_vec(rng, n_heads * head_dim * d_model, s));

		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, qtype, rand_vec(rng, d_ff * d_model, s));
	}

	std::string path = next_temp_gguf_path("qwen3_" + std::to_string(static_cast<uint32_t>(qtype)));
	if (!w.write(path))
		std::abort();
	return path;
}

static std::string write_synthetic_qwen35(GgmlType qtype, uint32_t seed, bool flip_head = false,
					  bool json_vocab = false)
{
	const uint32_t vocab        = 64;
	const uint32_t n_layers     = 4; /* layers 0,1,2 = LinearAttention, layer 3 = FullAttention */
	const uint32_t d_model      = 256;
	const uint32_t d_ff         = 256;
	const uint32_t n_heads      = 4;
	const uint32_t n_kv         = 2;
	const uint32_t head_dim     = 64;
	const uint32_t rotary_dim   = 32; /* partial RoPE */
	const uint32_t conv_k       = 4;
	const uint32_t ssm_kh       = 2;
	const uint32_t ssm_vh       = 4;
	const uint32_t ssm_kd       = 64;
	const uint32_t ssm_vd       = 64;
	const uint32_t ssm_inner    = ssm_vh * ssm_vd;                    /* 256 */
	const uint32_t ssm_qkv_dim  = 2 * ssm_kh * ssm_kd + ssm_inner;    /* 512 */

	std::mt19937 rng(seed);

	SyntheticGgufWriter w;
	w.add_string("general.architecture", "qwen35");
	w.add_u32("qwen35.block_count", n_layers);
	w.add_u32("qwen35.embedding_length", d_model);
	w.add_u32("qwen35.feed_forward_length", d_ff);
	w.add_u32("qwen35.attention.head_count", n_heads);
	w.add_u32("qwen35.attention.head_count_kv", n_kv);
	w.add_u32("qwen35.attention.key_length", head_dim);
	w.add_u32("qwen35.rope.dimension_count", rotary_dim);
	w.add_u32("qwen35.full_attention_interval", 4);
	w.add_u32("qwen35.ssm.conv_kernel", conv_k);
	w.add_u32("qwen35.ssm.state_size", ssm_kd);
	w.add_u32("qwen35.ssm.group_count", ssm_kh);
	w.add_u32("qwen35.ssm.time_step_rank", ssm_vh);
	w.add_u32("qwen35.ssm.inner_size", ssm_inner);
	w.add_u32("qwen35.context_length", 512);
	w.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35.rope.freq_base", 10000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", json_vocab ? make_json_vocab(vocab) : make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	/* Tied embeddings (no output.weight); scale up projections slightly so tokens evolve naturally */
	w.add_matrix_quant("token_embd.weight", d_model, vocab, qtype,
			   rand_vec(rng, d_model * vocab, 0.30f));
	auto out_norm = norm_vec(rng, d_model);
	if (flip_head) {
		for (float &x : out_norm)
			x = -x;
	}
	w.add_tensor_f32("output_norm.weight", {d_model}, out_norm);

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		/* Use post_attention_norm.weight just like real Qwen3.5 GGUFs */
		w.add_tensor_f32(p + "post_attention_norm.weight", {d_model}, norm_vec(rng, d_model));

		if (l < 3) {
			/* LinearAttention (Gated DeltaNet) */
			w.add_matrix_quant(p + "attn_qkv.weight", d_model, ssm_qkv_dim, qtype,
					   rand_vec(rng, d_model * ssm_qkv_dim, s));
			w.add_matrix_quant(p + "attn_gate.weight", d_model, ssm_inner, qtype,
					   rand_vec(rng, d_model * ssm_inner, s));
			w.add_matrix_quant(p + "ssm_alpha.weight", d_model, ssm_vh, GgmlType::F32,
					   rand_vec(rng, d_model * ssm_vh, s));
			w.add_matrix_quant(p + "ssm_beta.weight", d_model, ssm_vh, GgmlType::F32,
					   rand_vec(rng, d_model * ssm_vh, s));
			w.add_tensor_f32(p + "ssm_dt.bias", {ssm_vh}, rand_vec(rng, ssm_vh, 0.2f));
			/* Negative decay multipliers like real Qwen3.5 (-exp(A_log)) */
			std::vector<float> ssm_a(ssm_vh);
			for (uint32_t h = 0; h < ssm_vh; h++)
				ssm_a[h] = -0.35f - 0.15f * static_cast<float>(h);
			w.add_tensor_f32(p + "ssm_a", {ssm_vh}, ssm_a);
			w.add_tensor_f32(p + "ssm_conv1d.weight", {conv_k, ssm_qkv_dim},
					 rand_vec(rng, conv_k * ssm_qkv_dim, 0.3f));
			w.add_tensor_f32(p + "ssm_norm.weight", {ssm_vd}, norm_vec(rng, ssm_vd));
			w.add_matrix_quant(p + "ssm_out.weight", ssm_inner, d_model, qtype,
					   rand_vec(rng, ssm_inner * d_model, s * 2.5f));
		} else {
			/* FullAttention with gated Q projection (2 * n_heads * head_dim) + QK norm */
			w.add_tensor_f32(p + "attn_q_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_tensor_f32(p + "attn_k_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_matrix_quant(p + "attn_q.weight", d_model, 2 * n_heads * head_dim, qtype,
					   rand_vec(rng, d_model * 2 * n_heads * head_dim, s));
			w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, qtype,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, qtype,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, qtype,
					   rand_vec(rng, n_heads * head_dim * d_model, s * 2.5f));
		}

		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, qtype, rand_vec(rng, d_ff * d_model, s * 2.5f));
	}

	std::string path = next_temp_gguf_path(
		"qwen35_" + std::to_string(static_cast<uint32_t>(qtype)) + "_" +
		(flip_head ? "draft" : "target") + (json_vocab ? "_json" : ""));
	if (!w.write(path))
		std::abort();
	return path;
}

static float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return std::numeric_limits<float>::infinity();
	float m = 0.0f;
	for (size_t i = 0; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return std::numeric_limits<float>::infinity();
		m = std::max(m, std::fabs(a[i] - b[i]));
	}
	return m;
}

static bool tokens_equal(const std::vector<int32_t> &a, const std::vector<int32_t> &b)
{
	return a == b;
}

static const char *qtype_name(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:    return "F32";
	case GgmlType::F16:    return "F16";
	case GgmlType::BF16:   return "BF16";
	case GgmlType::Q4_0:   return "Q4_0";
	case GgmlType::Q5_0:   return "Q5_0";
	case GgmlType::Q5_1:   return "Q5_1";
	case GgmlType::Q8_0:   return "Q8_0";
	case GgmlType::Q4_K:   return "Q4_K";
	case GgmlType::Q5_K:   return "Q5_K";
	case GgmlType::Q6_K:   return "Q6_K";
	case GgmlType::IQ4_NL: return "IQ4_NL";
	default:             return "UNKNOWN";
	}
}

static void fail(const std::string &msg)
{
	throw std::runtime_error(msg);
}

static std::string write_synthetic_llama_or_qwen2(const std::string &arch,
						  GgmlType qtype,
						  uint32_t seed,
						  bool add_qkv_bias,
						  bool bad_bias_len = false,
						  int32_t eos_token = 1)
{
	const uint32_t vocab    = 64;
	const uint32_t n_layers = 2;
	const uint32_t d_model  = 128;
	const uint32_t d_ff     = 128;
	const uint32_t n_heads  = 4;
	const uint32_t n_kv     = 2;
	const uint32_t head_dim = 32;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", arch);
	w.add_u32(arch + ".block_count", n_layers);
	w.add_u32(arch + ".embedding_length", d_model);
	w.add_u32(arch + ".feed_forward_length", d_ff);
	w.add_u32(arch + ".attention.head_count", n_heads);
	w.add_u32(arch + ".attention.head_count_kv", n_kv);
	w.add_u32(arch + ".attention.key_length", head_dim);
	w.add_u32(arch + ".context_length", 256);
	w.add_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(arch + ".rope.freq_base", 10000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(eos_token));

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, 0.25f));
	w.add_tensor_f32("output_norm.weight", {d_model}, norm_vec(rng, d_model));
	w.add_matrix_quant("output.weight", d_model, vocab, qtype, rand_vec(rng, d_model * vocab, s));

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "ffn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_matrix_quant(p + "attn_q.weight", d_model, n_heads * head_dim, qtype,
				   rand_vec(rng, d_model * n_heads * head_dim, s));
		w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, qtype,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, qtype,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, qtype,
				   rand_vec(rng, n_heads * head_dim * d_model, s));
		if (add_qkv_bias) {
			const uint32_t q_b_len = bad_bias_len ? (n_heads * head_dim - 1u) : (n_heads * head_dim);
			w.add_tensor_f32(p + "attn_q.bias", {q_b_len}, rand_vec(rng, q_b_len, 0.2f));
			w.add_tensor_f32(p + "attn_k.bias", {n_kv * head_dim}, rand_vec(rng, n_kv * head_dim, 0.2f));
			w.add_tensor_f32(p + "attn_v.bias", {n_kv * head_dim}, rand_vec(rng, n_kv * head_dim, 0.2f));
			w.add_tensor_f32(p + "attn_output.bias", {d_model}, rand_vec(rng, d_model, 0.1f));
		}
		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, qtype, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, qtype, rand_vec(rng, d_ff * d_model, s));
	}

	std::string path = next_temp_gguf_path(
		arch + "_" + std::to_string(seed) + (bad_bias_len ? "_badbias" : "") +
		"_eos" + std::to_string(eos_token));
	if (!w.write(path))
		fail("failed writing synthetic GGUF: " + path);
	return path;
}

/* Synthetic Llama model with odd (n_kv * head_dim == 3) so odd-length FP16 KV slices
 * are not 4-byte aligned (half_bytes = 3 * n_tokens * 2), exercising MetalBackend's
 * unaligned transfer_layer_state() fallback in both zero-copy and staged modes. */
static std::string write_synthetic_odd_kv_llama(uint32_t seed)
{
	const uint32_t vocab      = 32;
	const uint32_t n_layers   = 2;
	const uint32_t d_model    = 32;
	const uint32_t d_ff       = 32;
	const uint32_t n_heads    = 2;
	const uint32_t n_kv       = 1;
	const uint32_t head_dim   = 3;
	const uint32_t rotary_dim = 2;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", "llama");
	w.add_u32("llama.block_count", n_layers);
	w.add_u32("llama.embedding_length", d_model);
	w.add_u32("llama.feed_forward_length", d_ff);
	w.add_u32("llama.attention.head_count", n_heads);
	w.add_u32("llama.attention.head_count_kv", n_kv);
	w.add_u32("llama.attention.key_length", head_dim);
	w.add_u32("llama.rope.dimension_count", rotary_dim);
	w.add_u32("llama.context_length", 128);
	w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("llama.rope.freq_base", 10000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, GgmlType::F32, rand_vec(rng, d_model * vocab, 0.25f));
	w.add_tensor_f32("output_norm.weight", {d_model}, norm_vec(rng, d_model));
	w.add_matrix_quant("output.weight", d_model, vocab, GgmlType::F32, rand_vec(rng, d_model * vocab, s));

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "ffn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_matrix_quant(p + "attn_q.weight", d_model, n_heads * head_dim, GgmlType::F32,
				   rand_vec(rng, d_model * n_heads * head_dim, s));
		w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, GgmlType::F32,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, GgmlType::F32,
				   rand_vec(rng, d_model * n_kv * head_dim, s));
		w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, GgmlType::F32,
				   rand_vec(rng, n_heads * head_dim * d_model, s));
		w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff, GgmlType::F32, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff, GgmlType::F32, rand_vec(rng, d_model * d_ff, s));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d_model, GgmlType::F32, rand_vec(rng, d_ff * d_model, s));
	}

	std::string path = next_temp_gguf_path("odd_kv_llama_" + std::to_string(seed));
	if (!w.write(path))
		fail("failed writing synthetic odd-KV GGUF: " + path);
	return path;
}

static void run_engine_or_fail(const EngineOptions &opts,
			       const std::vector<int32_t> &prompt,
			       RunStats &stats,
			       const std::string &label)
{
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(opts, &err);
	if (rc != 0)
		fail(label + " init failed (" + std::to_string(rc) + "): " + err);
	rc = eng.generate(prompt, opts.max_tokens, stats, nullptr, &err);
	if (rc != 0)
		fail(label + " generate failed (" + std::to_string(rc) + "): " + err);
	eng.shutdown();
}

static void test_qwen3_all_quants()
{
	const GgmlType types[] = {
		GgmlType::F32,
		GgmlType::F16,
		GgmlType::BF16,
		GgmlType::Q4_0,
		GgmlType::Q5_0,
		GgmlType::Q5_1,
		GgmlType::Q8_0,
		GgmlType::Q4_K,
		GgmlType::Q5_K,
		GgmlType::Q6_K,
		GgmlType::IQ4_NL,
	};
	const std::vector<int32_t> prompt = {5, 12, 23, 7, 41};

	for (GgmlType qt : types) {
		ScopedFile sf(write_synthetic_qwen3(qt, 100u + static_cast<uint32_t>(qt)));

		EngineOptions cpu_opts;
		cpu_opts.mode        = ExecMode::SingleCpu;
		cpu_opts.model_path  = sf.path;
		cpu_opts.context_len = 128;
		cpu_opts.max_tokens  = 6;
		cpu_opts.temperature = 0.0f;
		cpu_opts.dump_logits = true;

		RunStats cpu_st;
		run_engine_or_fail(cpu_opts, prompt, cpu_st, std::string("qwen3 cpu ") + qtype_name(qt));

		if (g_cpu_only) {
			std::printf("[PASS] qwen3 %-4s Cpu (cpu-only): gen=%u\n",
				    qtype_name(qt), cpu_st.generated_tokens);
			continue;
		}

		EngineOptions mtl_opts = cpu_opts;
		mtl_opts.mode          = ExecMode::SingleMetal;
		RunStats mtl_st;
		run_engine_or_fail(mtl_opts, prompt, mtl_st, std::string("qwen3 metal ") + qtype_name(qt));

		float err = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
		std::printf("[PASS] qwen3 %-4s Cpu vs Metal: max_logit_err=%.3e tokens_match=%d\n",
			    qtype_name(qt), err, tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids) ? 1 : 0);
		if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids))
			fail(std::string("qwen3 ") + qtype_name(qt) + " greedy token mismatch");
		if (err >= 1e-3f)
			fail(std::string("qwen3 ") + qtype_name(qt) + " logit error too large: " + std::to_string(err));
	}
}

static void test_llama_and_qwen2_arches()
{
	const std::vector<int32_t> prompt = {4, 15, 22, 9};

	/* 1. Llama (interleaved RoPE, rope_neox = false) */
	{
		ScopedFile sf(write_synthetic_llama_or_qwen2("llama", GgmlType::F16, 301u, false));
		EngineOptions cpu_opts;
		cpu_opts.mode        = ExecMode::SingleCpu;
		cpu_opts.model_path  = sf.path;
		cpu_opts.context_len = 64;
		cpu_opts.max_tokens  = 5;
		cpu_opts.dump_logits = true;
		RunStats cpu_st;
		run_engine_or_fail(cpu_opts, prompt, cpu_st, "llama cpu");

		if (!g_cpu_only) {
			EngineOptions mtl_opts = cpu_opts;
			mtl_opts.mode = ExecMode::SingleMetal;
			RunStats mtl_st;
			run_engine_or_fail(mtl_opts, prompt, mtl_st, "llama metal");
			float err = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
			if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids) || err >= 1e-3f)
				fail("llama interleaved RoPE parity mismatch: " + std::to_string(err));
			std::printf("[PASS] llama (interleaved RoPE) Cpu vs Metal: max_logit_err=%.3e\n", err);
		}
	}

	/* 2. Qwen2 (QKV + output biases) */
	{
		ScopedFile sf(write_synthetic_llama_or_qwen2("qwen2", GgmlType::Q8_0, 302u, true));
		EngineOptions cpu_opts;
		cpu_opts.mode        = ExecMode::SingleCpu;
		cpu_opts.model_path  = sf.path;
		cpu_opts.context_len = 64;
		cpu_opts.max_tokens  = 5;
		cpu_opts.dump_logits = true;
		RunStats cpu_st;
		run_engine_or_fail(cpu_opts, prompt, cpu_st, "qwen2 cpu");

		if (!g_cpu_only) {
			EngineOptions mtl_opts = cpu_opts;
			mtl_opts.mode = ExecMode::SingleMetal;
			RunStats mtl_st;
			run_engine_or_fail(mtl_opts, prompt, mtl_st, "qwen2 metal");
			float err = max_abs_diff(cpu_st.last_logits, mtl_st.last_logits);
			if (!tokens_equal(cpu_st.generated_ids, mtl_st.generated_ids) || err >= 1e-3f)
				fail("qwen2 QKV bias parity mismatch: " + std::to_string(err));
			std::printf("[PASS] qwen2 (QKV bias) Cpu vs Metal: max_logit_err=%.3e\n", err);
		}
	}

	/* 3. Mismatched attention bias length must be rejected by CpuRefBackend (and MetalBackend) */
	{
		ScopedFile sf(write_synthetic_llama_or_qwen2("qwen2", GgmlType::F32, 303u, true, true));
		DualGpuEngine eng;
		EngineOptions opts;
		opts.mode       = ExecMode::SingleCpu;
		opts.model_path = sf.path;
		if (eng.init(opts) != -EINVAL)
			fail("expected -EINVAL on mismatched Qwen2 attention bias length (Cpu)");
		if (!g_cpu_only) {
			opts.mode = ExecMode::SingleMetal;
			if (eng.init(opts) != -EINVAL)
				fail("expected -EINVAL on mismatched Qwen2 attention bias length (Metal)");
		}
		std::printf("[PASS] qwen2 mismatched attention bias length rejected (-EINVAL)\n");
	}
}

static void test_qwen35_hybrid_all_modes()
{
	ScopedFile target_sf(write_synthetic_qwen35(GgmlType::Q4_K, 777u, false));
	/* Head-flipped drafter guarantees draft/target disagreements to stress DeltaNet rollback */
	ScopedFile draft_sf(write_synthetic_qwen35(GgmlType::Q4_K, 777u, true));
	/* Slightly different seed drafter for partial speculative acceptance & Leviathan tests */
	ScopedFile mild_sf(write_synthetic_qwen35(GgmlType::Q8_0, 778u, false));

	const std::vector<int32_t> prompt = {3, 17, 29, 8, 52, 11, 44};
	const GpuChoice peer_gpu = g_cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;

	/* 1. SingleCpu vs SingleMetal + multi-call generate() reuse */
	EngineOptions base;
	base.model_path    = target_sf.path;
	base.context_len   = 128;
	base.max_tokens    = 8;
	base.prefill_chunk = 3; /* multi-chunk prefill */
	base.temperature   = 0.0f;
	base.dump_logits   = true;

	EngineOptions cpu_opts = base;
	cpu_opts.mode = ExecMode::SingleCpu;

	RunStats cpu_st;
	{
		DualGpuEngine eng;
		std::string err;
		if (eng.init(cpu_opts, &err) != 0)
			fail("qwen35 SingleCpu init failed: " + err);
		if (eng.generate(prompt, cpu_opts.max_tokens, cpu_st, nullptr, &err) != 0)
			fail("qwen35 SingleCpu generate #1 failed: " + err);
		RunStats cpu_st2;
		if (eng.generate(prompt, cpu_opts.max_tokens, cpu_st2, nullptr, &err) != 0)
			fail("qwen35 SingleCpu generate #2 failed: " + err);
		if (!tokens_equal(cpu_st.generated_ids, cpu_st2.generated_ids) ||
		    max_abs_diff(cpu_st.last_logits, cpu_st2.last_logits) != 0.0f)
			fail("multi-call generate() reuse produced non-identical output");
		eng.shutdown();
	}

	RunStats ref_st = cpu_st;
	if (!g_cpu_only) {
		EngineOptions mtl_opts = base;
		mtl_opts.mode = ExecMode::SingleMetal;
		run_engine_or_fail(mtl_opts, prompt, ref_st, "qwen35 SingleMetal");

		float err_single = max_abs_diff(cpu_st.last_logits, ref_st.last_logits);
		std::printf("[PASS] qwen35 SingleCpu vs SingleMetal: max_logit_err=%.3e gen=%u\n",
			    err_single, ref_st.generated_tokens);
		if (!tokens_equal(cpu_st.generated_ids, ref_st.generated_ids))
			fail("qwen35 SingleCpu vs SingleMetal token mismatch");
		if (err_single >= 1e-3f)
			fail("qwen35 SingleCpu vs SingleMetal logit error: " + std::to_string(err_single));
	}

	/* 2. LayerSplit (wire FP32 & FP16, plus force_staged = true) */
	for (int variant = 0; variant < 3; variant++) {
		const bool wire_f32     = (variant == 0);
		const bool force_staged = (variant == 2);
		EngineOptions ls = base;
		ls.mode         = ExecMode::LayerSplit;
		ls.split_layer  = 2;
		ls.first_gpu    = GpuChoice::Cpu;
		ls.second_gpu   = peer_gpu;
		ls.wire_f32     = wire_f32;
		ls.force_staged = force_staged;

		RunStats ls_st;
		run_engine_or_fail(ls, prompt, ls_st,
				   force_staged ? "qwen35 LayerSplit(staged)"
						: (wire_f32 ? "qwen35 LayerSplit(f32)" : "qwen35 LayerSplit(f16)"));

		float err_ls = max_abs_diff(ref_st.last_logits, ls_st.last_logits);
		float tol    = wire_f32 ? 1e-3f : 5e-3f;
		std::printf("[PASS] qwen35 LayerSplit(%s): max_logit_err=%.3e handoffs=%llu zero_copy=%d\n",
			    force_staged ? "f16,staged" : (wire_f32 ? "f32" : "f16"), err_ls,
			    static_cast<unsigned long long>(ls_st.handoff_count),
			    ls_st.shared_zero_copy ? 1 : 0);
		if (!tokens_equal(ref_st.generated_ids, ls_st.generated_ids))
			fail("qwen35 LayerSplit token mismatch");
		if (err_ls >= tol)
			fail("qwen35 LayerSplit logit error: " + std::to_string(err_ls));
		if (ls_st.handoff_count == 0)
			fail("qwen35 LayerSplit expected handoff_count > 0");
		if (force_staged && ls_st.shared_zero_copy)
			fail("force_staged expected shared_zero_copy == false");
	}

	/* 3. PrefillDecode (both directions, overlapped & chunked) */
	for (int dir = 0; dir < 2; dir++) {
		EngineOptions pd = base;
		pd.mode          = ExecMode::PrefillDecode;
		pd.prefill_gpu   = (dir == 0) ? GpuChoice::Cpu : peer_gpu;
		pd.decode_gpu    = (dir == 0) ? peer_gpu : GpuChoice::Cpu;
		pd.prefill_chunk = (dir == 0) ? 16 : 3;

		RunStats pd_st;
		run_engine_or_fail(pd, prompt, pd_st, dir == 0 ? "qwen35 PD(fwd)" : "qwen35 PD(rev)");

		float err_pd = max_abs_diff(ref_st.last_logits, pd_st.last_logits);
		std::printf("[PASS] qwen35 PrefillDecode(%s): max_logit_err=%.3e state_bytes=%zu\n",
			    dir == 0 ? "fwd" : "rev", err_pd, pd_st.state_transfer_bytes);
		if (!tokens_equal(ref_st.generated_ids, pd_st.generated_ids))
			fail("qwen35 PrefillDecode token mismatch");
		if (err_pd >= 1e-3f)
			fail("qwen35 PrefillDecode logit error: " + std::to_string(err_pd));
		if (pd_st.state_transfer_bytes == 0)
			fail("qwen35 PrefillDecode expected state_transfer_bytes > 0");
	}

	/* 3b. PrefillAccel (partial-layer [0, K) remote prefill + BoundaryHidden handoff,
	 *     covering single-chunk, multi-chunk, wire_f32=false/true, force_staged=true, auto & explicit K) */
	for (int variant = 0; variant < 3; variant++) {
		EngineOptions pa = base;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = (variant == 1) ? peer_gpu : GpuChoice::Cpu;
		pa.decode_gpu = (variant == 1) ? GpuChoice::Cpu : peer_gpu;
		pa.split_layer = (variant == 0) ? 0u : 2u; /* 0 = auto, 2 = explicit */
		pa.prefill_chunk = (variant == 0) ? 16u : 3u;
		pa.wire_f32 = (variant != 1);
		pa.force_staged = (variant == 2);
		pa.pd_min_prompt_tokens = 0u;

		RunStats pa_st;
		const char *label = (variant == 0)   ? "qwen35 PA(autoK,single,f32)"
		                    : (variant == 1) ? "qwen35 PA(rev,chunk,f16)"
		                                     : "qwen35 PA(staged,chunk,f32)";
		run_engine_or_fail(pa, prompt, pa_st, label);

		const float err_pa = max_abs_diff(ref_st.last_logits, pa_st.last_logits);
		std::printf("[PASS] %s: max_logit_err=%.3e state_bytes=%zu\n", label, err_pa,
		            pa_st.state_transfer_bytes);
		if (!tokens_equal(ref_st.generated_ids, pa_st.generated_ids))
			fail(std::string(label) + " token mismatch");
		if (err_pa >= 3e-3f)
			fail(std::string(label) + " logit error: " + std::to_string(err_pa));
		if (pa_st.state_transfer_bytes == 0u)
			fail(std::string(label) + " expected state_transfer_bytes > 0");
	}

	/* 4. Speculative (perturbed drafter forcing DeltaNet rollback) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_model_path = draft_sf.path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = peer_gpu;
		sp.draft_tokens     = 4;

		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen35 Speculative(perturbed)");

		float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen35 Speculative(perturbed): max_logit_err=%.3e drafted=%llu accepted=%llu rounds=%llu\n",
			    err_sp,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted),
			    static_cast<unsigned long long>(sp_st.spec_rounds));
		if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids))
			fail("qwen35 Speculative(perturbed) token mismatch vs reference");
		if (err_sp >= 1e-3f)
			fail("qwen35 Speculative(perturbed) logit mismatch: " + std::to_string(err_sp));
		if (sp_st.spec_drafted == 0 || sp_st.spec_rounds == 0)
			fail("qwen35 Speculative expected drafted > 0 and rounds > 0");
		if (sp_st.spec_accepted >= sp_st.spec_drafted)
			fail("qwen35 Speculative(perturbed) expected at least one forced rejection");
	}

	/* 5. Speculative (identical drafter -> 100% acceptance path + bonus token) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_model_path = target_sf.path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = peer_gpu;
		sp.draft_tokens     = 3;

		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen35 Speculative(exact)");

		float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen35 Speculative(exact): max_logit_err=%.3e drafted=%llu accepted=%llu (%.0f%%)\n",
			    err_sp,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted),
			    sp_st.spec_accept_rate() * 100.0);
		if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids))
			fail("qwen35 Speculative(exact) token mismatch vs reference");
		if (sp_st.spec_accepted != sp_st.spec_drafted)
			fail("qwen35 Speculative(exact) expected 100% draft acceptance");
		if (err_sp >= 1e-3f)
			fail("qwen35 Speculative(exact) logit mismatch: " + std::to_string(err_sp));
	}

	/* 6. Stochastic sampling (temp > 0, top_k, top_p) + Leviathan speculative decoding */
	{
		EngineOptions st_opts = base;
		st_opts.mode        = ExecMode::SingleCpu;
		st_opts.temperature = 0.8f;
		st_opts.top_k       = 16;
		st_opts.top_p       = 0.9f;
		st_opts.seed        = 1337u;
		st_opts.max_tokens  = 10;

		RunStats s1, s2;
		run_engine_or_fail(st_opts, prompt, s1, "stochastic run #1");
		run_engine_or_fail(st_opts, prompt, s2, "stochastic run #2");
		if (!tokens_equal(s1.generated_ids, s2.generated_ids))
			fail("stochastic sampling with same seed must be deterministic");

		/* Leviathan speculative sampling with mild drafter (tests accept + residual resample) */
		EngineOptions lsp = st_opts;
		lsp.mode             = ExecMode::Speculative;
		lsp.draft_model_path = mild_sf.path;
		lsp.draft_gpu        = GpuChoice::Cpu;
		lsp.target_gpu       = peer_gpu;
		lsp.draft_tokens     = 4;

		RunStats lsp_st;
		run_engine_or_fail(lsp, prompt, lsp_st, "qwen35 Speculative(Leviathan)");
		if (lsp_st.generated_tokens == 0 || lsp_st.spec_rounds == 0)
			fail("Leviathan speculative produced 0 tokens/rounds");
		std::printf("[PASS] qwen35 Speculative(Leviathan temp=0.8): gen=%u drafted=%llu accepted=%llu\n",
			    lsp_st.generated_tokens,
			    static_cast<unsigned long long>(lsp_st.spec_drafted),
			    static_cast<unsigned long long>(lsp_st.spec_accepted));
	}

	/* 7. Speculative K == 0 1-slot context fallback (prompt_len == context_len - 1) */
	{
		EngineOptions sp0 = base;
		sp0.mode             = ExecMode::Speculative;
		sp0.draft_model_path = target_sf.path;
		sp0.draft_gpu        = GpuChoice::Cpu;
		sp0.target_gpu       = peer_gpu;
		sp0.context_len      = static_cast<uint32_t>(prompt.size()) + 1u; /* 1 slot left -> K == 0 */
		sp0.max_tokens       = 4;
		sp0.draft_tokens     = 4;

		RunStats sp0_st;
		run_engine_or_fail(sp0, prompt, sp0_st, "qwen35 Speculative(K==0 fallback)");
		if (sp0_st.generated_tokens != 2u || sp0_st.spec_rounds != 0u)
			fail("K==0 fallback expected 2 generated tokens (1 prefill + 1 fallback) and 0 spec rounds");
		if (sp0_st.generated_ids[0] != ref_st.generated_ids[0] ||
		    sp0_st.generated_ids[1] != ref_st.generated_ids[1])
			fail("K==0 fallback tokens mismatch reference");
		std::printf("[PASS] qwen35 Speculative(K==0 1-slot fallback): gen=%u\n", sp0_st.generated_tokens);
	}

	/* 8. Speculative EOS mid-round termination */
	{
		/* Use a Llama model whose eos_token_id matches its 3rd greedy token */
		ScopedFile eos_probe(write_synthetic_llama_or_qwen2("llama", GgmlType::F32, 405u, false, false, 1));
		EngineOptions probe_opts;
		probe_opts.mode       = ExecMode::SingleCpu;
		probe_opts.model_path = eos_probe.path;
		probe_opts.max_tokens = 6;
		RunStats p_st;
		run_engine_or_fail(probe_opts, {3, 4, 5}, p_st, "eos probe");
		if (p_st.generated_ids.size() >= 3u) {
			const int32_t mid_eos = p_st.generated_ids[2];
			ScopedFile eos_model(write_synthetic_llama_or_qwen2("llama", GgmlType::F32, 405u, false, false, mid_eos));
			EngineOptions sp_eos;
			sp_eos.mode             = ExecMode::Speculative;
			sp_eos.model_path       = eos_model.path;
			sp_eos.draft_model_path = eos_model.path;
			sp_eos.draft_gpu        = GpuChoice::Cpu;
			sp_eos.target_gpu       = peer_gpu;
			sp_eos.draft_tokens     = 4;
			sp_eos.max_tokens       = 10;
			RunStats e_st;
			run_engine_or_fail(sp_eos, {3, 4, 5}, e_st, "Speculative(EOS mid-round)");
			if (e_st.generated_tokens != 3u || e_st.generated_ids.back() != mid_eos)
				fail("Speculative EOS mid-round did not stop on EOS token");
			std::printf("[PASS] Speculative(EOS mid-round): stopped cleanly at token 3 (id=%d)\n", mid_eos);
		}
	}

	/* 9. Speculative NaN temperature falls back cleanly to greedy (no OOB on draft_probs) */
	{
		EngineOptions sp_nan = base;
		sp_nan.mode             = ExecMode::Speculative;
		sp_nan.draft_model_path = target_sf.path;
		sp_nan.draft_gpu        = GpuChoice::Cpu;
		sp_nan.target_gpu       = peer_gpu;
		sp_nan.draft_tokens     = 3;
		sp_nan.temperature      = std::numeric_limits<float>::quiet_NaN();

		RunStats nan_st;
		run_engine_or_fail(sp_nan, prompt, nan_st, "qwen35 Speculative(NaN temp)");
		if (!tokens_equal(nan_st.generated_ids, ref_st.generated_ids))
			fail("Speculative(NaN temp) tokens diverged from greedy reference");
		std::printf("[PASS] qwen35 Speculative(NaN temp -> greedy): gen=%u\n", nan_st.generated_tokens);
	}

	/* 10. PrefillDecode with force_staged=true on odd-element FP16 KV slice (both directions) */
	{
		ScopedFile odd_sf(write_synthetic_odd_kv_llama(606u));
		const std::vector<int32_t> odd_prompt = {2, 5, 9}; /* 3 tokens * 3 elems * 2 B = 18 B (unaligned!) */

		EngineOptions odd_ref_opts;
		odd_ref_opts.mode        = ExecMode::SingleCpu;
		odd_ref_opts.model_path  = odd_sf.path;
		odd_ref_opts.max_tokens  = 4;
		odd_ref_opts.dump_logits = true;
		RunStats odd_ref;
		run_engine_or_fail(odd_ref_opts, odd_prompt, odd_ref, "odd-KV SingleCpu");

		for (int dir = 0; dir < 2; dir++) {
			EngineOptions pd_st_opts = odd_ref_opts;
			pd_st_opts.mode         = ExecMode::PrefillDecode;
			pd_st_opts.prefill_gpu  = (dir == 0) ? peer_gpu : GpuChoice::Cpu;
			pd_st_opts.decode_gpu   = (dir == 0) ? GpuChoice::Cpu : peer_gpu;
			pd_st_opts.force_staged = true;

			RunStats pd_st;
			const char *label = (dir == 0) ? "odd-KV PrefillDecode(peer->CPU, staged)"
						       : "odd-KV PrefillDecode(CPU->peer, staged)";
			run_engine_or_fail(pd_st_opts, odd_prompt, pd_st, label);
			const float diff = max_abs_diff(odd_ref.last_logits, pd_st.last_logits);
			if (!tokens_equal(odd_ref.generated_ids, pd_st.generated_ids) || diff > 5e-3f)
				fail(std::string(label) + " parity mismatch: diff=" + std::to_string(diff));
			std::printf("[PASS] %s: max_diff=%.6g\n", label, diff);
		}
	}
}

static void test_hardening_and_telemetry()
{
	/* 1. RunStats::decode_tok_s() divides by (generated_tokens - 1) */
	{
		RunStats st;
		st.decode_ms = 1000.0;
		st.generated_tokens = 1u;
		if (st.decode_tok_s() != 0.0)
			fail("decode_tok_s() must be 0.0 when generated_tokens == 1");
		st.generated_tokens = 11u;
		if (std::fabs(st.decode_tok_s() - 10.0) > 1e-6)
			fail("decode_tok_s() must divide by (generated_tokens - 1)");
	}

	/* 2. CpuRefBackend missing alloc_state() guards & uint32_t pos+n_tokens overflow */
	{
		ScopedFile sf(write_synthetic_qwen35(GgmlType::F32, 901u, false));
		GgufFile gguf;
		ModelConfig cfg;
		if (gguf.open(sf.path) != 0 || gguf.parse_model_config(cfg) != 0)
			fail("hardening GGUF open failed");

		auto cpu = create_cpu_backend();
		if (cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0)
			fail("cpu load_model failed");

		/* Before alloc_state(), all state-dependent methods must return -EINVAL safely */
		if (cpu->snapshot_recurrent_state() != -EINVAL ||
		    cpu->rollback_recurrent_state() != -EINVAL ||
		    cpu->run_layer_range(0u, 1u, 0u, 1u) != -EINVAL)
			fail("CpuRefBackend did not guard unallocated states_");

		if (cpu->alloc_state(16u) != 0)
			fail("cpu alloc_state failed");
		const int32_t tok = 3;
		if (cpu->embed_tokens(&tok, 1u) != 0)
			fail("cpu embed_tokens failed");

		/* uint32_t wrap-around: UINT32_MAX + 1 == 0 <= 16 would have bypassed naive check */
		if (cpu->run_layer_range(0u, 1u, UINT32_MAX, 1u) != -EINVAL)
			fail("CpuRefBackend did not catch pos + n_tokens uint32_t wrap-around");

		/* Extreme-small positive temperature must converge cleanly to greedy argmax (no +inf inversion) */
		{
			EngineOptions greedy_o;
			greedy_o.mode       = ExecMode::SingleCpu;
			greedy_o.model_path = sf.path;
			greedy_o.max_tokens = 4;
			greedy_o.temperature = 0.0f;
			RunStats g_st;
			run_engine_or_fail(greedy_o, {3, 4, 5}, g_st, "tiny-temp greedy ref");

			EngineOptions tiny_o = greedy_o;
			tiny_o.temperature = 1e-38f;
			tiny_o.seed        = 123u;
			RunStats t_st;
			run_engine_or_fail(tiny_o, {3, 4, 5}, t_st, "tiny-temp 1e-38");
			if (!tokens_equal(g_st.generated_ids, t_st.generated_ids))
				fail("temperature=1e-38f inverted/diverged from greedy argmax");
		}

		/* MetalBackend unaligned wire_f32 byte_offset must return -EINVAL */
		if (!g_cpu_only) {
			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			if (macrdna_metal_ctx_create(&mctx) != 0)
				fail("macrdna_metal_ctx_create failed");
			auto mtl = create_metal_backend(mctx);
			if (!mtl || mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0 ||
			    mtl->alloc_state(16u) != 0 || mtl->embed_tokens(&tok, 1u) != 0)
				fail("metal setup failed");

			void *raw = nullptr;
			if (posix_memalign(&raw, 16384u, 16384u) != 0 || !raw)
				fail("posix_memalign(16384) failed");
			std::memset(raw, 0, 16384u);
			struct AlignedGuard {
				void *p;
				~AlignedGuard() { std::free(p); }
			} raw_guard{raw};

			if (macrdna_metal_buf_wrap(mctx, raw, 0u, 16384u,
						  MACRDNA_METAL_FLAG_FORCE_STAGED, nullptr, nullptr, &shared) != 0)
				fail("macrdna_metal_buf_wrap(16 KiB aligned, FORCE_STAGED) failed");
			if (mtl->write_hidden_to_shared(shared, 2u, 1u, true) != -EINVAL)
				fail("MetalBackend did not reject unaligned wire_f32 byte_offset=2");
			if (mtl->export_layer_state(0u, 0u, 1u, shared, 2u) != -EINVAL)
				fail("MetalBackend did not reject unaligned state transfer byte_offset=2");
			(void)macrdna_metal_buf_destroy(shared);
			mtl.reset();
			macrdna_metal_ctx_destroy(mctx);
		}
	}

	std::printf("[PASS] hardening & telemetry checks passed\n");
}

static std::string write_synthetic_qwen35moe(uint32_t seed, bool flip_head = false, bool force_high_accept = false,
					     bool json_vocab = false)
{
	const uint32_t vocab        = 64;
	const uint32_t n_trunk      = 4; /* 0..2 Linear, 3 Full */
	const uint32_t n_mtp        = 1; /* blk.4.nextn.* embedded MTP */
	const uint32_t d_model      = 256;
	const uint32_t n_experts    = 8;
	const uint32_t top_k        = 2;
	const uint32_t d_ff_exp     = 256;
	const uint32_t d_ff_sh      = 256;
	const uint32_t n_heads      = 4;
	const uint32_t n_kv         = 2;
	const uint32_t head_dim     = 64;
	const uint32_t rotary_dim   = 32;
	const uint32_t conv_k       = 4;
	const uint32_t ssm_kh       = 2;
	const uint32_t ssm_vh       = 4;
	const uint32_t ssm_kd       = 64;
	const uint32_t ssm_vd       = 64;
	const uint32_t ssm_inner    = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv_dim  = 2 * ssm_kh * ssm_kd + ssm_inner;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", "qwen35moe");
	w.add_u32("qwen35moe.block_count", n_trunk + n_mtp);
	w.add_u32("qwen35moe.nextn_predict_layers", n_mtp);
	w.add_u32("qwen35moe.embedding_length", d_model);
	w.add_u32("qwen35moe.expert_count", n_experts);
	w.add_u32("qwen35moe.expert_used_count", top_k);
	w.add_u32("qwen35moe.expert_feed_forward_length", d_ff_exp);
	w.add_u32("qwen35moe.expert_shared_feed_forward_length", d_ff_sh);
	w.add_u32("qwen35moe.attention.head_count", n_heads);
	w.add_u32("qwen35moe.attention.head_count_kv", n_kv);
	w.add_u32("qwen35moe.attention.key_length", head_dim);
	w.add_u32("qwen35moe.rope.dimension_count", rotary_dim);
	w.add_u32("qwen35moe.full_attention_interval", 4);
	w.add_u32("qwen35moe.ssm.conv_kernel", conv_k);
	w.add_u32("qwen35moe.ssm.state_size", ssm_kd);
	w.add_u32("qwen35moe.ssm.group_count", ssm_kh);
	w.add_u32("qwen35moe.ssm.time_step_rank", ssm_vh);
	w.add_u32("qwen35moe.ssm.inner_size", ssm_inner);
	w.add_u32("qwen35moe.context_length", 512);
	w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35moe.rope.freq_base", 10000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", json_vocab ? make_json_vocab(vocab) : make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = (force_high_accept ? 0.05f : 1.0f) / std::sqrt(static_cast<float>(d_model));
	if (force_high_accept) {
		std::vector<float> emb(d_model * vocab, 0.25f);
		for (size_t i = 0; i < emb.size(); i++)
			emb[i] += 0.02f * static_cast<float>((i * 7u) % 11u);
		w.add_matrix_quant("token_embd.weight", d_model, vocab, GgmlType::F32, emb);
	} else {
		w.add_matrix_quant("token_embd.weight", d_model, vocab, GgmlType::Q8_0, rand_vec(rng, d_model * vocab, 0.30f));
	}
	auto out_norm = force_high_accept ? std::vector<float>(d_model, 1.0f) : norm_vec(rng, d_model);
	if (flip_head) {
		for (float &x : out_norm)
			x = -x;
	}
	w.add_tensor_f32("output_norm.weight", {d_model}, out_norm);
	if (force_high_accept) {
		std::vector<float> head_w(d_model * vocab, -0.02f);
		for (uint32_t j = 0; j < d_model; j++)
			head_w[static_cast<size_t>(7u) * d_model + j] = 0.25f;
		w.add_matrix_quant("output.weight", d_model, vocab, GgmlType::F32, head_w);
	} else {
		w.add_matrix_quant("output.weight", d_model, vocab, GgmlType::Q6_K, rand_vec(rng, d_model * vocab, s * 2.0f));
	}

	auto add_moe_ffn = [&](const std::string &p) {
		w.add_matrix_quant(p + "ffn_gate_inp.weight", d_model, n_experts, GgmlType::F32,
				   rand_vec(rng, d_model * n_experts, 0.25f));
		w.add_tensor_3d_quant(p + "ffn_gate_exps.weight", d_model, d_ff_exp, n_experts, GgmlType::Q4_K,
				      rand_vec(rng, d_model * d_ff_exp * n_experts, s));
		w.add_tensor_3d_quant(p + "ffn_up_exps.weight", d_model, d_ff_exp, n_experts, GgmlType::Q4_K,
				      rand_vec(rng, d_model * d_ff_exp * n_experts, s));
		w.add_tensor_3d_quant(p + "ffn_down_exps.weight", d_ff_exp, d_model, n_experts, GgmlType::Q5_K,
				      rand_vec(rng, d_ff_exp * d_model * n_experts, s * 2.0f));
		w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {d_model}, rand_vec(rng, d_model, 0.2f));
		w.add_matrix_quant(p + "ffn_gate_shexp.weight", d_model, d_ff_sh, GgmlType::Q8_0,
				   rand_vec(rng, d_model * d_ff_sh, s));
		w.add_matrix_quant(p + "ffn_up_shexp.weight", d_model, d_ff_sh, GgmlType::Q8_0,
				   rand_vec(rng, d_model * d_ff_sh, s));
		w.add_matrix_quant(p + "ffn_down_shexp.weight", d_ff_sh, d_model, GgmlType::Q8_0,
				   rand_vec(rng, d_ff_sh * d_model, s * 2.0f));
	};

	for (uint32_t l = 0; l < n_trunk + n_mtp; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "attn_norm.weight", {d_model}, norm_vec(rng, d_model));
		w.add_tensor_f32(p + "post_attention_norm.weight", {d_model}, norm_vec(rng, d_model));

		if (l < 3) {
			w.add_matrix_quant(p + "attn_qkv.weight", d_model, ssm_qkv_dim, GgmlType::Q8_0,
					   rand_vec(rng, d_model * ssm_qkv_dim, s));
			w.add_matrix_quant(p + "attn_gate.weight", d_model, ssm_inner, GgmlType::Q8_0,
					   rand_vec(rng, d_model * ssm_inner, s));
			w.add_matrix_quant(p + "ssm_alpha.weight", d_model, ssm_vh, GgmlType::F32,
					   rand_vec(rng, d_model * ssm_vh, s));
			w.add_matrix_quant(p + "ssm_beta.weight", d_model, ssm_vh, GgmlType::F32,
					   rand_vec(rng, d_model * ssm_vh, s));
			w.add_tensor_f32(p + "ssm_dt.bias", {ssm_vh}, rand_vec(rng, ssm_vh, 0.2f));
			std::vector<float> ssm_a(ssm_vh);
			for (uint32_t h = 0; h < ssm_vh; h++)
				ssm_a[h] = -0.35f - 0.12f * static_cast<float>(h);
			w.add_tensor_f32(p + "ssm_a", {ssm_vh}, ssm_a);
			w.add_tensor_f32(p + "ssm_conv1d.weight", {conv_k, ssm_qkv_dim},
					 rand_vec(rng, conv_k * ssm_qkv_dim, 0.3f));
			w.add_tensor_f32(p + "ssm_norm.weight", {ssm_vd}, norm_vec(rng, ssm_vd));
			w.add_matrix_quant(p + "ssm_out.weight", ssm_inner, d_model, GgmlType::Q8_0,
					   rand_vec(rng, ssm_inner * d_model, s * 2.0f));
		} else {
			w.add_tensor_f32(p + "attn_q_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_tensor_f32(p + "attn_k_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_matrix_quant(p + "attn_q.weight", d_model, 2 * n_heads * head_dim, GgmlType::Q8_0,
					   rand_vec(rng, d_model * 2 * n_heads * head_dim, s));
			w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, GgmlType::Q8_0,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, GgmlType::Q8_0,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, GgmlType::Q8_0,
					   rand_vec(rng, n_heads * head_dim * d_model, s * 2.0f));
		}
		if (l == n_trunk) {
			if (force_high_accept) {
				std::vector<float> eh_w(2 * d_model * d_model, 0.0f);
				for (uint32_t r = 0; r < d_model; r++) {
					eh_w[static_cast<size_t>(r) * (2 * d_model) + r] = 0.5f;
					eh_w[static_cast<size_t>(r) * (2 * d_model) + d_model + r] = 0.5f;
				}
				w.add_matrix_quant(p + "nextn.eh_proj.weight", 2 * d_model, d_model, GgmlType::F32, eh_w);
				w.add_tensor_f32(p + "nextn.enorm.weight", {d_model}, std::vector<float>(d_model, 1.0f));
				w.add_tensor_f32(p + "nextn.hnorm.weight", {d_model}, std::vector<float>(d_model, 1.0f));
				w.add_tensor_f32(p + "nextn.shared_head_norm.weight", {d_model}, std::vector<float>(d_model, 1.0f));
			} else {
				w.add_matrix_quant(p + "nextn.eh_proj.weight", 2 * d_model, d_model, GgmlType::Q8_0,
						   rand_vec(rng, 2 * d_model * d_model, s));
				w.add_tensor_f32(p + "nextn.enorm.weight", {d_model}, norm_vec(rng, d_model));
				w.add_tensor_f32(p + "nextn.hnorm.weight", {d_model}, norm_vec(rng, d_model));
				w.add_tensor_f32(p + "nextn.shared_head_norm.weight", {d_model}, norm_vec(rng, d_model));
			}
		}
		add_moe_ffn(p);
	}

	std::string path = "/tmp/cinder_parity_qwen35moe_" + std::to_string(getpid()) + "_" +
			   (force_high_accept ? "hiacc" : (flip_head ? "draft" : "target")) +
			   (json_vocab ? "_json" : "") + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

static void test_qwen35moe_all_modes()
{
	ScopedFile target_sf(write_synthetic_qwen35moe(1337u, false));
	ScopedFile draft_sf(write_synthetic_qwen35moe(1337u, true));
	const std::vector<int32_t> prompt = {4, 15, 22, 9, 48, 12, 33};
	const GpuChoice peer_gpu = g_cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;

	EngineOptions base;
	base.model_path    = target_sf.path;
	base.context_len   = 128;
	base.max_tokens    = 8;
	base.prefill_chunk = 4;
	base.temperature   = 0.0f;
	base.dump_logits   = true;

	EngineOptions cpu_opts = base;
	cpu_opts.mode = ExecMode::SingleCpu;

	RunStats cpu_st;
	run_engine_or_fail(cpu_opts, prompt, cpu_st, "qwen35moe SingleCpu");

	RunStats ref_st = cpu_st;
	if (!g_cpu_only) {
		EngineOptions mtl_opts = base;
		mtl_opts.mode = ExecMode::SingleMetal;
		run_engine_or_fail(mtl_opts, prompt, ref_st, "qwen35moe SingleMetal");

		float err_single = max_abs_diff(cpu_st.last_logits, ref_st.last_logits);
		std::printf("[PASS] qwen35moe SingleCpu vs SingleMetal: max_logit_err=%.3e gen=%u\n",
			    err_single, ref_st.generated_tokens);
		if (!tokens_equal(cpu_st.generated_ids, ref_st.generated_ids) || err_single >= 1e-3f)
			fail("qwen35moe SingleCpu vs SingleMetal mismatch: " + std::to_string(err_single));
	} else {
		std::printf("[PASS] qwen35moe SingleCpu (cpu-only): gen=%u\n", cpu_st.generated_tokens);
	}

	/* LayerSplit */
	{
		EngineOptions ls = base;
		ls.mode        = ExecMode::LayerSplit;
		ls.split_layer = 2;
		ls.first_gpu   = GpuChoice::Cpu;
		ls.second_gpu  = peer_gpu;
		ls.wire_f32    = true;
		RunStats ls_st;
		run_engine_or_fail(ls, prompt, ls_st, "qwen35moe LayerSplit");
		float err_ls = max_abs_diff(ref_st.last_logits, ls_st.last_logits);
		std::printf("[PASS] qwen35moe LayerSplit(f32): max_logit_err=%.3e\n", err_ls);
		if (!tokens_equal(ref_st.generated_ids, ls_st.generated_ids) || err_ls >= 1e-3f)
			fail("qwen35moe LayerSplit mismatch");
	}

	/* ExpertSplit (both directions: peer trunk + Cpu worker, and Cpu trunk + peer worker; f32 & f16 wire) */
	const int n_es_cfgs = g_cpu_only ? 2 : 3;
	for (int cfg_i = 0; cfg_i < n_es_cfgs; cfg_i++) {
		EngineOptions es = base;
		es.mode         = ExecMode::ExpertSplit;
		es.first_gpu    = (cfg_i == 2) ? GpuChoice::Cpu : peer_gpu;
		es.second_gpu   = (cfg_i == 2) ? peer_gpu : GpuChoice::Cpu;
		es.expert_ratio = 0.375f; /* 3 of 8 experts on worker */
		es.wire_f32     = (cfg_i != 1);

		RunStats es_st;
		std::string lbl = cfg_i == 0 ? "qwen35moe ExpertSplit(peer+Cpu,f32)"
				: cfg_i == 1 ? "qwen35moe ExpertSplit(peer+Cpu,f16)"
					     : "qwen35moe ExpertSplit(Cpu+Mtl,f32)";
		run_engine_or_fail(es, prompt, es_st, lbl);

		float err_es = max_abs_diff(ref_st.last_logits, es_st.last_logits);
		float tol    = es.wire_f32 ? 1e-3f : 5e-3f;
		std::printf("[PASS] %s: max_logit_err=%.3e active=%llu skip=%llu\n",
			    lbl.c_str(), err_es,
			    static_cast<unsigned long long>(es_st.expert_split_active_layers),
			    static_cast<unsigned long long>(es_st.expert_split_skip_layers));
		if (!tokens_equal(ref_st.generated_ids, es_st.generated_ids) || err_es >= tol)
			fail(lbl + " mismatch: " + std::to_string(err_es));
		if (es_st.expert_split_active_layers == 0)
			fail(lbl + " expected expert_split_active_layers > 0");
	}

	/* Zero-Replay Speculative (forced rejection!) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_mode       = DraftMode::External;
		sp.draft_model_path = draft_sf.path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = peer_gpu;
		sp.draft_tokens     = 4;
		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen35moe ZeroReplaySpec(reject)");
		float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen35moe ZeroReplaySpec(reject): max_logit_err=%.3e zero_replay=%d drafted=%llu accepted=%llu\n",
			    err_sp, sp_st.spec_zero_replay ? 1 : 0,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted));
		if (!sp_st.spec_zero_replay)
			fail("qwen35moe expected spec_zero_replay == true");
		if (sp_st.spec_drafted == 0)
			fail("qwen35moe ZeroReplaySpec(reject) expected drafted > 0");
		if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids) || err_sp >= 1e-3f)
			fail("qwen35moe ZeroReplaySpec(reject) mismatch");
		if (sp_st.spec_accepted >= sp_st.spec_drafted)
			fail("qwen35moe ZeroReplaySpec(reject) expected forced rejections");
	}

	/* Native Embedded MTP Speculative (Cpu->peer, plus Metal->Metal zero-copy & staged when !g_cpu_only) */
	const int n_mtp_cfgs = g_cpu_only ? 1 : 3;
	for (int mtp_cfg = 0; mtp_cfg < n_mtp_cfgs; mtp_cfg++) {
		EngineOptions sp = base;
		sp.mode         = ExecMode::Speculative;
		sp.draft_mode   = DraftMode::Mtp;
		sp.draft_gpu    = (mtp_cfg == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
		sp.target_gpu   = peer_gpu;
		sp.draft_tokens = 3;
		sp.force_staged = (mtp_cfg == 2);
		std::string lbl = (mtp_cfg == 0) ? "qwen35moe NativeMTP(Cpu->peer)"
				: (mtp_cfg == 1) ? "qwen35moe NativeMTP(Metal->Metal)"
						 : "qwen35moe NativeMTP(Metal->Metal,staged)";
		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, lbl);
		float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] %s: max_logit_err=%.3e zero_replay=%d drafted=%llu accepted=%llu\n",
			    lbl.c_str(), err_sp, sp_st.spec_zero_replay ? 1 : 0,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted));
		if (!sp_st.spec_zero_replay)
			fail(lbl + " expected spec_zero_replay == true");
		if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids) || err_sp >= 1e-3f)
			fail(lbl + " mismatch");
		if (sp_st.spec_drafted == 0)
			fail(lbl + " expected drafted > 0");
	}

	/* Direct CpuRefBackend vs MetalBackend run_mtp_step parity: batched (logits=nullptr) -> chained (h_shared=nullptr) */
	if (!g_cpu_only) {
		GgufFile g;
		ModelConfig cfg;
		std::string err;
		if (g.open(target_sf.path, &err) != 0 || g.parse_model_config(cfg, &err) != 0)
			fail("direct MTP open/parse failed: " + err);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *hbuf = nullptr;
		if (macrdna_metal_ctx_create(&mctx) != 0)
			fail("direct MTP metal ctx failed");

		auto cpu_b = create_cpu_backend();
		auto mtl_b = create_metal_backend(mctx);
		ExpertSlice ms{};
		ms.load_mtp = true;
		if (cpu_b->load_model(g, cfg, 0u, 0u, true, true, ms) != 0 ||
		    mtl_b->load_model(g, cfg, 0u, 0u, true, true, ms) != 0 ||
		    cpu_b->alloc_state(64u) != 0 || mtl_b->alloc_state(64u) != 0) {
			mtl_b.reset();
			macrdna_metal_ctx_destroy(mctx);
			fail("direct MTP load/alloc failed");
		}

		const size_t n_pf = 3u;
		const size_t h_elems = n_pf * cfg.residual_dim();
		const size_t buf_sz = ((h_elems * sizeof(float) + MACRDNA_METAL_PAGE_SIZE - 1u) /
				       MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw_h = nullptr;
		if (posix_memalign(&raw_h, MACRDNA_METAL_PAGE_SIZE, buf_sz) != 0 || !raw_h) {
			mtl_b.reset();
			macrdna_metal_ctx_destroy(mctx);
			fail("direct MTP posix_memalign failed");
		}
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx, raw_h, 0u, buf_sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &hbuf) != 0) {
			std::free(raw_h);
			mtl_b.reset();
			macrdna_metal_ctx_destroy(mctx);
			fail("direct MTP hbuf wrap failed");
		}
		macrdna_metal_buf_info bi{};
		macrdna_metal_buf_get_info(hbuf, &bi);
		std::mt19937 rng_h(999u);
		auto h_vals = rand_vec(rng_h, static_cast<uint32_t>(h_elems), 0.4f);
		std::memcpy(bi.cpu_ptr, h_vals.data(), h_elems * sizeof(float));
		macrdna_metal_buf_sync_to_metal(hbuf, 0u, h_elems * sizeof(float));

		const int32_t pf_toks[3] = {4, 15, 22};
		const int32_t dec_tok    = 9;
		std::vector<float> cpu_logits(cfg.vocab_size, 0.0f);
		std::vector<float> mtl_logits(cfg.vocab_size, 0.0f);

		/* Step 1: batched MTP KV prefill (n=3, logits_out=nullptr) */
		if (cpu_b->run_mtp_step(pf_toks, 0u, 3u, hbuf, 0u, true, nullptr) != 0 ||
		    mtl_b->run_mtp_step(pf_toks, 0u, 3u, hbuf, 0u, true, nullptr) != 0 ||
		    mtl_b->sync() != 0) {
			mtl_b.reset();
			macrdna_metal_buf_destroy(hbuf);
			macrdna_metal_ctx_destroy(mctx);
			fail("direct MTP batched step failed");
		}
		/* Step 2: chained decode (n=1, h_shared=nullptr) reads last row (row 2) of mtp_h_buf_ */
		if (cpu_b->run_mtp_step(&dec_tok, 3u, 1u, nullptr, 0u, true, cpu_logits.data()) != 0 ||
		    mtl_b->run_mtp_step(&dec_tok, 3u, 1u, nullptr, 0u, true, mtl_logits.data()) != 0 ||
		    mtl_b->sync() != 0) {
			mtl_b.reset();
			macrdna_metal_buf_destroy(hbuf);
			macrdna_metal_ctx_destroy(mctx);
			fail("direct MTP chained step failed");
		}
		mtl_b.reset();
		macrdna_metal_buf_destroy(hbuf);
		macrdna_metal_ctx_destroy(mctx);

		float err_mtp = max_abs_diff(cpu_logits, mtl_logits);
		std::printf("[PASS] qwen35moe direct run_mtp_step(batched->chained) Cpu vs Metal: max_logit_err=%.3e\n",
			    err_mtp);
		if (err_mtp >= 1e-3f)
			fail("direct run_mtp_step Cpu vs Metal mismatch: " + std::to_string(err_mtp));
	}

	/* Native MTP high-acceptance (n_accepted == K across multiple rounds, verifying zero KV hole!) */
	{
		ScopedFile sf_hi(write_synthetic_qwen35moe(2026u, false, true));

		EngineOptions hi_base = base;
		hi_base.model_path    = sf_hi.path;
		hi_base.max_tokens    = 12;
		hi_base.prefill_chunk = 4;

		EngineOptions hi_ref = hi_base;
		hi_ref.mode = g_cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
		RunStats hi_ref_st;
		run_engine_or_fail(hi_ref, prompt, hi_ref_st,
				   g_cpu_only ? "qwen35moe hiacc SingleCpu" : "qwen35moe hiacc SingleMetal");

		const int n_hi_drafters = g_cpu_only ? 1 : 2;
		for (int d_i = 0; d_i < n_hi_drafters; d_i++) {
			EngineOptions sp = hi_base;
			sp.mode         = ExecMode::Speculative;
			sp.draft_mode   = DraftMode::Mtp;
			sp.draft_gpu    = (d_i == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
			sp.target_gpu   = peer_gpu;
			sp.draft_tokens = 3;
			std::string lbl = (d_i == 0) ? "qwen35moe NativeMTP(hiacc,Cpu->peer)"
						     : "qwen35moe NativeMTP(hiacc,Metal->Metal)";
			RunStats sp_st;
			run_engine_or_fail(sp, prompt, sp_st, lbl);
			float err_hi = max_abs_diff(hi_ref_st.last_logits, sp_st.last_logits);
			std::printf("[PASS] %s: max_logit_err=%.3e rounds=%llu drafted=%llu accepted=%llu\n",
				    lbl.c_str(), err_hi,
				    static_cast<unsigned long long>(sp_st.spec_rounds),
				    static_cast<unsigned long long>(sp_st.spec_drafted),
				    static_cast<unsigned long long>(sp_st.spec_accepted));
			if (!sp_st.spec_zero_replay)
				fail(lbl + " expected spec_zero_replay == true");
			if (!tokens_equal(hi_ref_st.generated_ids, sp_st.generated_ids) || err_hi >= 1e-3f)
				fail(lbl + " mismatch");
			if (sp_st.spec_rounds < 2u || sp_st.spec_drafted == 0 ||
			    sp_st.spec_accepted != sp_st.spec_drafted)
				fail(lbl + " expected 100% acceptance (n_accepted == K) across multiple rounds");
		}
	}
}

static std::string write_synthetic_qwen4exp(uint32_t seed, bool flip_head = false, bool use_fused = false)
{
	const uint32_t vocab        = 64;
	const uint32_t n_layers     = 4; /* 0,1,2 Linear (layer 1 has PLE), 3 Full + QSA */
	const uint32_t d_model      = 256;
	const uint32_t hc_mult      = 4;
	const uint32_t hc_dim       = d_model * hc_mult; /* 1024 */
	const uint32_t hc_lr        = 64;
	const uint32_t n_experts    = 8;
	const uint32_t top_k        = 2;
	const uint32_t d_ff_exp     = 160; /* non-multiple of 256 -> Q5_1 just like real Flash-Next (640)! */
	const uint32_t d_ff_sh      = 160;
	const uint32_t n_heads      = 4;
	const uint32_t n_kv         = 2;
	const uint32_t head_dim     = 64;
	const uint32_t rotary_dim   = 32;
	const uint32_t conv_k       = 4;
	const uint32_t ssm_kh       = 2;
	const uint32_t ssm_vh       = 4;
	const uint32_t ssm_kd       = 64;
	const uint32_t ssm_vd       = 64;
	const uint32_t ssm_inner    = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv_dim  = 2 * ssm_kh * ssm_kd + ssm_inner;
	const uint32_t idx_nh       = 2;
	const uint32_t idx_hd       = 64;
	const uint32_t idx_topk     = 4; /* small so prompt_len=9 triggers sparse QSA! */
	const uint32_t idx_kpool    = 2;
	const uint32_t ple_ngram    = 3;
	const uint32_t ple_hpg      = 2;
	const uint32_t ple_nh       = (ple_ngram - 1) * ple_hpg; /* 4 */
	const uint32_t ple_hd       = 32;
	const uint32_t ple_emb_dim  = ple_nh * ple_hd; /* 128 */
	const uint32_t ple_ck       = 4;
	const uint32_t ple_rows     = 256;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", "qwen4exp");
	w.add_u32("qwen4exp.block_count", n_layers);
	w.add_u32("qwen4exp.embedding_length", d_model);
	w.add_u32("qwen4exp.expert_count", n_experts);
	w.add_u32("qwen4exp.expert_used_count", top_k);
	w.add_u32("qwen4exp.expert_feed_forward_length", d_ff_exp);
	w.add_u32("qwen4exp.expert_shared_feed_forward_length", d_ff_sh);
	w.add_u32("qwen4exp.attention.head_count", n_heads);
	w.add_u32("qwen4exp.attention.head_count_kv", n_kv);
	w.add_u32("qwen4exp.attention.key_length", head_dim);
	w.add_u32("qwen4exp.rope.dimension_count", rotary_dim);
	w.add_u32("qwen4exp.full_attention_interval", 4);
	w.add_u32("qwen4exp.ssm.conv_kernel", conv_k);
	w.add_u32("qwen4exp.ssm.state_size", ssm_kd);
	w.add_u32("qwen4exp.ssm.group_count", ssm_kh);
	w.add_u32("qwen4exp.ssm.time_step_rank", ssm_vh);
	w.add_u32("qwen4exp.ssm.inner_size", ssm_inner);
	w.add_u32("qwen4exp.hyper_connection.count", hc_mult);
	w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	w.add_u32("qwen4exp.attention.indexer.head_count", idx_nh);
	w.add_u32("qwen4exp.attention.indexer.key_length", idx_hd);
	w.add_u32("qwen4exp.attention.indexer.top_k", idx_topk);
	w.add_u32_array("qwen4exp.attention.compress_ratios", {0u, 0u, 0u, idx_kpool});
	w.add_u32_array("qwen4exp.ple.layers", {1u});
	w.add_u32("qwen4exp.ple.ngram_size", ple_ngram);
	w.add_u32("qwen4exp.ple.heads_per_ngram", ple_hpg);
	w.add_u32("qwen4exp.ple.conv_kernel", ple_ck);
	w.add_u32("qwen4exp.ple.eos_token_id", 1u);
	w.add_u32("qwen4exp.ple.image_token_id", 2u);
	w.add_u32("qwen4exp.embedding_length_per_layer_input", ple_hd);
	w.add_u64_array("qwen4exp.ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
	w.add_u64_array("qwen4exp.ple.head_offsets", {0ull, 61ull, 120ull, 181ull});
	w.add_u64_array("qwen4exp.ple.head_vocab_sizes", {61ull, 59ull, 61ull, 67ull});
	w.add_u32("qwen4exp.context_length", 512);
	w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, GgmlType::Q8_0, rand_vec(rng, d_model * vocab, 0.30f));
	auto head_norm = norm_vec(rng, hc_dim);
	if (flip_head) {
		for (float &x : head_norm)
			x = -x;
	}
	w.add_tensor_f32("output_hc_norm.weight", {hc_dim}, head_norm);
	w.add_matrix_quant("output_hc_down.weight", hc_dim, hc_lr, GgmlType::Q8_0, rand_vec(rng, hc_dim * hc_lr, shc));
	w.add_matrix_quant("output_hc_up.weight", hc_lr, hc_dim, GgmlType::Q8_0, rand_vec(rng, hc_lr * hc_dim, 0.15f));
	w.add_matrix_quant("output.weight", d_model, vocab, GgmlType::Q8_0, rand_vec(rng, d_model * vocab, s * 2.0f));
	w.add_matrix_quant("per_layer_token_embd.weight", ple_hd, ple_rows, GgmlType::IQ4_NL,
			   rand_vec(rng, ple_hd * ple_rows, 0.25f));
	if (use_fused)
		w.add_tensor_f32("per_layer_token_embd.scale", {1u}, {1.75f});

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(p + "hc_attn_norm.weight", {hc_dim}, norm_vec(rng, hc_dim));
		w.add_matrix_quant(p + "hc_attn_up.weight", hc_lr, hc_dim, GgmlType::Q8_0, rand_vec(rng, hc_lr * hc_dim, 0.15f));
		if (use_fused) {
			w.add_matrix_quant(p + "hc_attn_down_inject.weight", hc_dim, hc_lr + hc_mult, GgmlType::Q8_0,
					   rand_vec(rng, hc_dim * (hc_lr + hc_mult), shc));
		} else {
			w.add_matrix_quant(p + "hc_attn_down.weight", hc_dim, hc_lr, GgmlType::Q8_0, rand_vec(rng, hc_dim * hc_lr, shc));
			w.add_matrix_quant(p + "hc_attn_inject.weight", hc_dim, hc_mult, GgmlType::F32, rand_vec(rng, hc_dim * hc_mult, shc));
		}

		w.add_tensor_f32(p + "hc_ffn_norm.weight", {hc_dim}, norm_vec(rng, hc_dim));
		w.add_matrix_quant(p + "hc_ffn_up.weight", hc_lr, hc_dim, GgmlType::Q8_0, rand_vec(rng, hc_lr * hc_dim, 0.15f));
		if (use_fused) {
			w.add_matrix_quant(p + "hc_ffn_down_inject.weight", hc_dim, hc_lr + hc_mult, GgmlType::Q8_0,
					   rand_vec(rng, hc_dim * (hc_lr + hc_mult), shc));
		} else {
			w.add_matrix_quant(p + "hc_ffn_down.weight", hc_dim, hc_lr, GgmlType::Q8_0, rand_vec(rng, hc_dim * hc_lr, shc));
			w.add_matrix_quant(p + "hc_ffn_inject.weight", hc_dim, hc_mult, GgmlType::F32, rand_vec(rng, hc_dim * hc_mult, shc));
		}

		if (l == 1) {
			w.add_matrix_quant(p + "ple_key.weight", ple_emb_dim, hc_dim, GgmlType::Q8_0,
					   rand_vec(rng, ple_emb_dim * hc_dim, s));
			w.add_matrix_quant(p + "ple_value.weight", ple_emb_dim, d_model, GgmlType::Q8_0,
					   rand_vec(rng, ple_emb_dim * d_model, s));
			w.add_tensor_f32(p + "ple_norm_key.weight", {hc_dim}, norm_vec(rng, hc_dim));
			w.add_tensor_f32(p + "ple_norm_query.weight", {hc_dim}, norm_vec(rng, hc_dim));
			w.add_tensor_f32(p + "ple_norm_conv.weight", {hc_dim}, norm_vec(rng, hc_dim));
			w.add_tensor_f32(p + "ple_conv1d.weight", {ple_ck, hc_dim}, rand_vec(rng, ple_ck * hc_dim, 0.25f));
		}

		if (l < 3) {
			if (use_fused) {
				w.add_matrix_quant(p + "attn_qkvz.weight", d_model, ssm_qkv_dim + ssm_inner, GgmlType::Q8_0,
						   rand_vec(rng, d_model * (ssm_qkv_dim + ssm_inner), s));
				w.add_matrix_quant(p + "ssm_ba.weight", d_model, 2 * ssm_vh, GgmlType::F32,
						   rand_vec(rng, d_model * 2 * ssm_vh, s));
			} else {
				w.add_matrix_quant(p + "attn_qkv.weight", d_model, ssm_qkv_dim, GgmlType::Q8_0,
						   rand_vec(rng, d_model * ssm_qkv_dim, s));
				w.add_matrix_quant(p + "attn_gate.weight", d_model, ssm_inner, GgmlType::Q8_0,
						   rand_vec(rng, d_model * ssm_inner, s));
				w.add_matrix_quant(p + "ssm_alpha.weight", d_model, ssm_vh, GgmlType::F32,
						   rand_vec(rng, d_model * ssm_vh, s));
				w.add_matrix_quant(p + "ssm_beta.weight", d_model, ssm_vh, GgmlType::F32,
						   rand_vec(rng, d_model * ssm_vh, s));
			}
			w.add_tensor_f32(p + "ssm_dt.bias", {ssm_vh}, rand_vec(rng, ssm_vh, 0.2f));
			std::vector<float> ssm_a(ssm_vh);
			for (uint32_t h = 0; h < ssm_vh; h++)
				ssm_a[h] = -0.35f - 0.12f * static_cast<float>(h);
			w.add_tensor_f32(p + "ssm_a", {ssm_vh}, ssm_a);
			w.add_tensor_f32(p + "ssm_conv1d.weight", {conv_k, ssm_qkv_dim},
					 rand_vec(rng, conv_k * ssm_qkv_dim, 0.3f));
			w.add_tensor_f32(p + "ssm_norm.weight", {ssm_vd}, norm_vec(rng, ssm_vd));
			w.add_matrix_quant(p + "ssm_out.weight", ssm_inner, d_model, GgmlType::Q8_0,
					   rand_vec(rng, ssm_inner * d_model, s * 2.0f));
		} else {
			w.add_tensor_f32(p + "attn_q_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_tensor_f32(p + "attn_k_norm.weight", {head_dim}, norm_vec(rng, head_dim));
			w.add_matrix_quant(p + "attn_q.weight", d_model, 2 * n_heads * head_dim, GgmlType::Q8_0,
					   rand_vec(rng, d_model * 2 * n_heads * head_dim, s));
			w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, GgmlType::Q8_0,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, GgmlType::Q8_0,
					   rand_vec(rng, d_model * n_kv * head_dim, s));
			w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, GgmlType::Q8_0,
					   rand_vec(rng, n_heads * head_dim * d_model, s * 2.0f));
			/* QSA Indexer */
			w.add_matrix_quant(p + "indexer.q_proj.weight", d_model, idx_nh * idx_hd, GgmlType::BF16,
					   rand_vec(rng, d_model * idx_nh * idx_hd, s));
			w.add_matrix_quant(p + "indexer.k_proj.weight", d_model, idx_hd, GgmlType::BF16,
					   rand_vec(rng, d_model * idx_hd, s));
			w.add_tensor_f32(p + "indexer.q_norm.weight", {idx_hd}, norm_vec(rng, idx_hd));
			w.add_tensor_f32(p + "indexer.k_norm.weight", {idx_hd}, norm_vec(rng, idx_hd));
		}

		/* MoE FFN with Q5_1 down_exps (just like real Flash-Next ne0=640!) */
		w.add_matrix_quant(p + "ffn_gate_inp.weight", d_model, n_experts, GgmlType::F32,
				   rand_vec(rng, d_model * n_experts, 0.25f));
		if (use_fused) {
			w.add_tensor_3d_quant(p + "ffn_gate_up_exps.weight", d_model, 2 * d_ff_exp, n_experts, GgmlType::Q4_K,
					      rand_vec(rng, d_model * 2 * d_ff_exp * n_experts, s));
		} else {
			w.add_tensor_3d_quant(p + "ffn_gate_exps.weight", d_model, d_ff_exp, n_experts, GgmlType::Q4_K,
					      rand_vec(rng, d_model * d_ff_exp * n_experts, s));
			w.add_tensor_3d_quant(p + "ffn_up_exps.weight", d_model, d_ff_exp, n_experts, GgmlType::Q4_K,
					      rand_vec(rng, d_model * d_ff_exp * n_experts, s));
		}
		w.add_tensor_3d_quant(p + "ffn_down_exps.weight", d_ff_exp, d_model, n_experts, GgmlType::Q5_1,
				      rand_vec(rng, d_ff_exp * d_model * n_experts, s * 2.0f));
		w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {d_model}, rand_vec(rng, d_model, 0.2f));
		w.add_matrix_quant(p + "ffn_gate_shexp.weight", d_model, d_ff_sh, GgmlType::Q8_0,
				   rand_vec(rng, d_model * d_ff_sh, s));
		w.add_matrix_quant(p + "ffn_up_shexp.weight", d_model, d_ff_sh, GgmlType::Q8_0,
				   rand_vec(rng, d_model * d_ff_sh, s));
		w.add_matrix_quant(p + "ffn_down_shexp.weight", d_ff_sh, d_model, GgmlType::Q8_0,
				   rand_vec(rng, d_ff_sh * d_model, s * 2.0f));
	}

	std::string path = "/tmp/cinder_parity_qwen4exp_" + std::to_string(getpid()) + "_" +
			   (use_fused ? "fused" : (flip_head ? "draft" : "target")) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

static std::string write_synthetic_qwen4exp_standalone_mtp(uint32_t seed, uint32_t d_model = 256)
{
	const uint32_t vocab        = 64;
	const uint32_t hc_mult      = 4;
	const uint32_t hc_dim       = d_model * hc_mult;
	const uint32_t hc_lr        = 64;
	const uint32_t d_ff_mtp     = 320; /* Dense SwiGLU MTP on MoE-declared config, > d_ff_exp */
	const uint32_t n_heads      = 4;
	const uint32_t n_kv         = 2;
	const uint32_t head_dim     = 64;
	const uint32_t rotary_dim   = 32;

	std::mt19937 rng(seed);
	SyntheticGgufWriter w;
	w.add_string("general.architecture", "qwen4exp");
	w.add_u32("qwen4exp.block_count", 1);
	w.add_u32("qwen4exp.nextn_predict_layers", 1);
	w.add_u32("qwen4exp.embedding_length", d_model);
	w.add_u32("qwen4exp.feed_forward_length", d_ff_mtp);
	w.add_u32("qwen4exp.expert_count", 8);
	w.add_u32("qwen4exp.expert_used_count", 2);
	w.add_u32("qwen4exp.expert_feed_forward_length", 160);
	w.add_u32("qwen4exp.attention.head_count", n_heads);
	w.add_u32("qwen4exp.attention.head_count_kv", n_kv);
	w.add_u32("qwen4exp.attention.key_length", head_dim);
	w.add_u32("qwen4exp.rope.dimension_count", rotary_dim);
	w.add_u32("qwen4exp.full_attention_interval", 1);
	w.add_u32("qwen4exp.hyper_connection.count", hc_mult);
	w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	w.add_u32("qwen4exp.context_length", 512);
	w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1);

	const float s = 1.0f / std::sqrt(static_cast<float>(d_model));
	const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
	w.add_matrix_quant("token_embd.weight", d_model, vocab, GgmlType::Q8_0, rand_vec(rng, d_model * vocab, 0.30f));
	w.add_tensor_f32("output_hc_norm.weight", {hc_dim}, norm_vec(rng, hc_dim));
	w.add_matrix_quant("output_hc_down.weight", hc_dim, hc_lr, GgmlType::Q8_0, rand_vec(rng, hc_dim * hc_lr, shc));
	w.add_matrix_quant("output_hc_up.weight", hc_lr, hc_dim, GgmlType::Q8_0, rand_vec(rng, hc_lr * hc_dim, 0.15f));
	w.add_matrix_quant("output.weight", d_model, vocab, GgmlType::Q8_0, rand_vec(rng, d_model * vocab, s * 2.0f));

	const std::string p = "blk.0.";
	/* per_stream_eh: enorm [d_model], hnorm [hc_dim], eh_proj [2 * d_model, d_model] */
	w.add_tensor_f32(p + "nextn.enorm.weight", {d_model}, norm_vec(rng, d_model));
	w.add_tensor_f32(p + "nextn.hnorm.weight", {hc_dim}, norm_vec(rng, hc_dim));
	w.add_matrix_quant(p + "nextn.eh_proj.weight", 2 * d_model, d_model, GgmlType::Q8_0,
			   rand_vec(rng, 2 * d_model * d_model, s));

	w.add_tensor_f32(p + "hc_attn_norm.weight", {hc_dim}, norm_vec(rng, hc_dim));
	w.add_matrix_quant(p + "hc_attn_down_inject.weight", hc_dim, hc_lr + hc_mult, GgmlType::Q8_0,
			   rand_vec(rng, hc_dim * (hc_lr + hc_mult), shc));
	w.add_matrix_quant(p + "hc_attn_up.weight", hc_lr, hc_dim, GgmlType::Q8_0, rand_vec(rng, hc_lr * hc_dim, 0.15f));

	w.add_tensor_f32(p + "hc_ffn_norm.weight", {hc_dim}, norm_vec(rng, hc_dim));
	w.add_matrix_quant(p + "hc_ffn_down_inject.weight", hc_dim, hc_lr + hc_mult, GgmlType::Q8_0,
			   rand_vec(rng, hc_dim * (hc_lr + hc_mult), shc));
	w.add_matrix_quant(p + "hc_ffn_up.weight", hc_lr, hc_dim, GgmlType::Q8_0, rand_vec(rng, hc_lr * hc_dim, 0.15f));

	w.add_tensor_f32(p + "attn_q_norm.weight", {head_dim}, norm_vec(rng, head_dim));
	w.add_tensor_f32(p + "attn_k_norm.weight", {head_dim}, norm_vec(rng, head_dim));
	w.add_matrix_quant(p + "attn_q.weight", d_model, 2 * n_heads * head_dim, GgmlType::Q8_0,
			   rand_vec(rng, d_model * 2 * n_heads * head_dim, s));
	w.add_matrix_quant(p + "attn_k.weight", d_model, n_kv * head_dim, GgmlType::Q8_0,
			   rand_vec(rng, d_model * n_kv * head_dim, s));
	w.add_matrix_quant(p + "attn_v.weight", d_model, n_kv * head_dim, GgmlType::Q8_0,
			   rand_vec(rng, d_model * n_kv * head_dim, s));
	w.add_matrix_quant(p + "attn_output.weight", n_heads * head_dim, d_model, GgmlType::Q8_0,
			   rand_vec(rng, n_heads * head_dim * d_model, s * 2.0f));

	/* Dense SwiGLU FFN (exercises max_d_ff_ from mtp_.layer when layers_.empty()!) */
	w.add_matrix_quant(p + "ffn_gate.weight", d_model, d_ff_mtp, GgmlType::Q8_0, rand_vec(rng, d_model * d_ff_mtp, s));
	w.add_matrix_quant(p + "ffn_up.weight", d_model, d_ff_mtp, GgmlType::Q8_0, rand_vec(rng, d_model * d_ff_mtp, s));
	w.add_matrix_quant(p + "ffn_down.weight", d_ff_mtp, d_model, GgmlType::Q8_0, rand_vec(rng, d_ff_mtp * d_model, s * 2.0f));

	std::string path = "/tmp/cinder_parity_qwen4exp_mtp_" + std::to_string(getpid()) + "_" +
			   std::to_string(d_model) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

static void test_qwen4exp_all_modes()
{
	ScopedFile target_sf(write_synthetic_qwen4exp(4242u, false));
	ScopedFile draft_sf(write_synthetic_qwen4exp(4242u, true));
	/* 9 tokens > indexer_top_k (4) so sparse QSA block selection actively fires! */
	const std::vector<int32_t> prompt = {5, 19, 31, 7, 42, 13, 28, 3, 55};
	const GpuChoice peer_gpu = g_cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;

	EngineOptions base;
	base.model_path    = target_sf.path;
	base.context_len   = 128;
	base.max_tokens    = 6;
	base.prefill_chunk = 5;
	base.temperature   = 0.0f;
	base.dump_logits   = true;

	EngineOptions cpu_opts = base;
	cpu_opts.mode = ExecMode::SingleCpu;

	RunStats cpu_st;
	run_engine_or_fail(cpu_opts, prompt, cpu_st, "qwen4exp SingleCpu");

	RunStats ref_st = cpu_st;
	if (!g_cpu_only) {
		EngineOptions mtl_opts = base;
		mtl_opts.mode = ExecMode::SingleMetal;
		run_engine_or_fail(mtl_opts, prompt, ref_st, "qwen4exp SingleMetal");

		float err_single = max_abs_diff(cpu_st.last_logits, ref_st.last_logits);
		std::printf("[PASS] qwen4exp SingleCpu vs SingleMetal (mHC+QSA+PLE+MoE): max_logit_err=%.3e gen=%u\n",
			    err_single, ref_st.generated_tokens);
		if (!tokens_equal(cpu_st.generated_ids, ref_st.generated_ids) || err_single >= 1e-3f)
			fail("qwen4exp SingleCpu vs SingleMetal mismatch: " + std::to_string(err_single));
	} else {
		std::printf("[PASS] qwen4exp SingleCpu (cpu-only, mHC+QSA+PLE+MoE): gen=%u\n",
			    cpu_st.generated_tokens);
	}

	/* LayerSplit (4x mHC hidden transfer!) */
	{
		EngineOptions ls = base;
		ls.mode        = ExecMode::LayerSplit;
		ls.split_layer = 2;
		ls.first_gpu   = GpuChoice::Cpu;
		ls.second_gpu  = peer_gpu;
		ls.wire_f32    = true;
		RunStats ls_st;
		run_engine_or_fail(ls, prompt, ls_st, "qwen4exp LayerSplit(4x mHC)");
		float err_ls = max_abs_diff(ref_st.last_logits, ls_st.last_logits);
		std::printf("[PASS] qwen4exp LayerSplit(4x mHC,f32): max_logit_err=%.3e\n", err_ls);
		if (!tokens_equal(ref_st.generated_ids, ls_st.generated_ids) || err_ls >= 1e-3f)
			fail("qwen4exp LayerSplit mismatch: " + std::to_string(err_ls));
	}

	/* ExpertSplit (peer trunk + Cpu worker on qwen4exp mHC+PLE+QSA+MoE) */
	{
		EngineOptions es = base;
		es.mode         = ExecMode::ExpertSplit;
		es.first_gpu    = peer_gpu;
		es.second_gpu   = GpuChoice::Cpu;
		es.expert_ratio = 0.375f;
		es.wire_f32     = true;
		RunStats es_st;
		run_engine_or_fail(es, prompt, es_st, "qwen4exp ExpertSplit(peer+Cpu)");
		float err_es = max_abs_diff(ref_st.last_logits, es_st.last_logits);
		std::printf("[PASS] qwen4exp ExpertSplit(peer+Cpu,f32): max_logit_err=%.3e active=%llu\n",
			    err_es, static_cast<unsigned long long>(es_st.expert_split_active_layers));
		if (!tokens_equal(ref_st.generated_ids, es_st.generated_ids) || err_es >= 1e-3f)
			fail("qwen4exp ExpertSplit mismatch: " + std::to_string(err_es));
		if (es_st.expert_split_active_layers == 0)
			fail("qwen4exp ExpertSplit expected expert_split_active_layers > 0");
	}

	/* PrefillDecode (Cpu -> peer: exports KV + QSA keys + DeltaNet + PLE conv state!) */
	{
		EngineOptions pd = base;
		pd.mode          = ExecMode::PrefillDecode;
		pd.prefill_gpu   = GpuChoice::Cpu;
		pd.decode_gpu    = peer_gpu;
		pd.prefill_chunk = 16;
		RunStats pd_st;
		run_engine_or_fail(pd, prompt, pd_st, "qwen4exp PrefillDecode(Cpu->peer)");
		float err_pd = max_abs_diff(ref_st.last_logits, pd_st.last_logits);
		std::printf("[PASS] qwen4exp PrefillDecode(Cpu->peer): max_logit_err=%.3e state_bytes=%zu\n",
			    err_pd, pd_st.state_transfer_bytes);
		if (!tokens_equal(ref_st.generated_ids, pd_st.generated_ids) || err_pd >= 1e-3f)
			fail("qwen4exp PrefillDecode mismatch: " + std::to_string(err_pd));
		if (pd_st.state_transfer_bytes == 0)
			fail("qwen4exp PrefillDecode expected state_transfer_bytes > 0");
	}

	/* PrefillAccel (Cpu -> peer: partial [0, K) state + 4x mHC BoundaryHidden + PLE on secondary) */
	{
		EngineOptions pa = base;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = GpuChoice::Cpu;
		pa.decode_gpu = peer_gpu;
		pa.split_layer = 2u;
		pa.prefill_chunk = 4u;
		pa.wire_f32 = true;
		pa.pd_min_prompt_tokens = 0u;
		RunStats pa_st;
		run_engine_or_fail(pa, prompt, pa_st, "qwen4exp PrefillAccel(Cpu->peer)");
		const float err_pa = max_abs_diff(ref_st.last_logits, pa_st.last_logits);
		std::printf("[PASS] qwen4exp PrefillAccel(Cpu->peer): max_logit_err=%.3e "
		            "state_bytes=%zu\n",
		            err_pa, pa_st.state_transfer_bytes);
		if (!tokens_equal(ref_st.generated_ids, pa_st.generated_ids) || err_pa >= 2e-3f)
			fail("qwen4exp PrefillAccel mismatch: " + std::to_string(err_pa));
		if (pa_st.state_transfer_bytes == 0u)
			fail("qwen4exp PrefillAccel expected state_transfer_bytes > 0");
	}

	/* Zero-Replay Speculative (forced rejection verifying BOTH DeltaNet + PLE dilated-conv rollback!) */
	{
		EngineOptions sp = base;
		sp.mode             = ExecMode::Speculative;
		sp.draft_mode       = DraftMode::External;
		sp.draft_model_path = draft_sf.path;
		sp.draft_gpu        = GpuChoice::Cpu;
		sp.target_gpu       = peer_gpu;
		sp.draft_tokens     = 3;
		RunStats sp_st;
		run_engine_or_fail(sp, prompt, sp_st, "qwen4exp ZeroReplaySpec(PLE+GDN rollback)");
		float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
		std::printf("[PASS] qwen4exp ZeroReplaySpec(PLE+GDN): max_logit_err=%.3e zero_replay=%d drafted=%llu accepted=%llu\n",
			    err_sp, sp_st.spec_zero_replay ? 1 : 0,
			    static_cast<unsigned long long>(sp_st.spec_drafted),
			    static_cast<unsigned long long>(sp_st.spec_accepted));
		if (!sp_st.spec_zero_replay)
			fail("qwen4exp expected spec_zero_replay == true");
		if (sp_st.spec_drafted == 0)
			fail("qwen4exp ZeroReplaySpec expected drafted > 0");
		if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids) || err_sp >= 1e-3f)
			fail("qwen4exp ZeroReplaySpec mismatch: " + std::to_string(err_sp));
		if (sp_st.spec_accepted >= sp_st.spec_drafted)
			fail("qwen4exp ZeroReplaySpec expected forced rejections");
	}

	/* Standalone qwen4exp --mtp-model (per_stream_eh + mHC + dense SwiGLU MTP, Cpu & Metal drafters) */
	{
		ScopedFile mtp_sf(write_synthetic_qwen4exp_standalone_mtp(7777u, 256u));
		const int n_mtp_drafters = g_cpu_only ? 1 : 2;
		for (int d_i = 0; d_i < n_mtp_drafters; d_i++) {
			EngineOptions sp = base;
			sp.mode           = ExecMode::Speculative;
			sp.draft_mode     = DraftMode::Mtp;
			sp.mtp_model_path = mtp_sf.path;
			sp.draft_gpu      = (d_i == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
			sp.target_gpu     = peer_gpu;
			sp.draft_tokens   = 3;
			std::string lbl   = (d_i == 0) ? "qwen4exp StandaloneMTP(Cpu->peer)"
						       : "qwen4exp StandaloneMTP(Metal->Metal)";
			RunStats sp_st;
			run_engine_or_fail(sp, prompt, sp_st, lbl);
			float err_sp = max_abs_diff(ref_st.last_logits, sp_st.last_logits);
			std::printf("[PASS] %s: max_logit_err=%.3e zero_replay=%d drafted=%llu accepted=%llu\n",
				    lbl.c_str(), err_sp, sp_st.spec_zero_replay ? 1 : 0,
				    static_cast<unsigned long long>(sp_st.spec_drafted),
				    static_cast<unsigned long long>(sp_st.spec_accepted));
			if (!sp_st.spec_zero_replay)
				fail(lbl + " expected spec_zero_replay == true");
			if (sp_st.spec_drafted == 0)
				fail(lbl + " expected drafted > 0");
			if (!tokens_equal(ref_st.generated_ids, sp_st.generated_ids) || err_sp >= 1e-3f)
				fail(lbl + " mismatch");
		}

		/* Standalone --mtp-model with mismatched d_model must be rejected with -EINVAL */
		ScopedFile bad_mtp_sf(write_synthetic_qwen4exp_standalone_mtp(7778u, 128u));
		EngineOptions bad_sp = base;
		bad_sp.mode           = ExecMode::Speculative;
		bad_sp.draft_mode     = DraftMode::Mtp;
		bad_sp.mtp_model_path = bad_mtp_sf.path;
		bad_sp.draft_gpu      = GpuChoice::Cpu;
		bad_sp.target_gpu     = peer_gpu;
		DualGpuEngine bad_eng;
		std::string err;
		if (bad_eng.init(bad_sp, &err) != -EINVAL)
			fail("expected -EINVAL for mismatched standalone --mtp-model d_model");
		std::printf("[PASS] qwen4exp mismatched standalone --mtp-model rejected (-EINVAL)\n");

		/* EngineOptions NaN/Inf validation for hip_vram_budget_gb and expert_ratio */
		EngineOptions nan_opts = base;
		nan_opts.mode = ExecMode::SingleCpu;
		nan_opts.hip_vram_budget_gb = std::numeric_limits<float>::quiet_NaN();
		if (bad_eng.init(nan_opts, &err) != -EINVAL)
			fail("expected -EINVAL for NaN hip_vram_budget_gb");
		nan_opts = base;
		nan_opts.mode = ExecMode::SingleCpu;
		nan_opts.hip_vram_budget_gb = std::numeric_limits<float>::infinity();
		if (bad_eng.init(nan_opts, &err) != -EINVAL)
			fail("expected -EINVAL for Inf hip_vram_budget_gb");
		nan_opts = base;
		nan_opts.mode = ExecMode::SingleCpu;
		nan_opts.hip_vram_budget_gb = -std::numeric_limits<float>::infinity();
		if (bad_eng.init(nan_opts, &err) != -EINVAL)
			fail("expected -EINVAL for -Inf hip_vram_budget_gb");
		nan_opts = base;
		nan_opts.mode = ExecMode::SingleCpu;
		nan_opts.hip_vram_budget_gb = -1.0f;
		if (bad_eng.init(nan_opts, &err) != -EINVAL)
			fail("expected -EINVAL for negative hip_vram_budget_gb");
		nan_opts = base;
		nan_opts.mode = ExecMode::SingleCpu;
		nan_opts.hip_vram_budget_gb = 0.0f; /* 0 = auto-detect, accepted */
		if (bad_eng.init(nan_opts, &err) != 0)
			fail("expected hip_vram_budget_gb = 0 (auto) to be accepted: " + err);
		bad_eng.shutdown();
		nan_opts = base;
		nan_opts.mode = ExecMode::SingleCpu;
		nan_opts.expert_ratio = std::numeric_limits<float>::quiet_NaN();
		if (bad_eng.init(nan_opts, &err) != -EINVAL)
			fail("expected -EINVAL for NaN expert_ratio");
		nan_opts = base;
		nan_opts.mode = ExecMode::SingleCpu;
		nan_opts.expert_ratio = 1.5f;
		if (bad_eng.init(nan_opts, &err) != -EINVAL)
			fail("expected -EINVAL for out-of-range expert_ratio");
		std::printf("[PASS] EngineOptions NaN/Inf/out-of-range validation (-EINVAL)\n");

		/* Auto HIP VRAM budget: 87.5% of the reported VRAM (GiB), 28.0 when unreported, explicit value wins */
		constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
		if (EngineOptions{}.hip_vram_budget_gb != 0.0f)
			fail("EngineOptions::hip_vram_budget_gb must default to 0 (auto)");
		if (resolve_auto_hip_budget_gb(0.0f, 16ull * kGiB) != 14.0f)
			fail("auto HIP budget for 16 GiB expected 14.0 GB");
		if (resolve_auto_hip_budget_gb(0.0f, 32ull * kGiB) != 28.0f)
			fail("auto HIP budget for 32 GiB expected 28.0 GB");
		if (resolve_auto_hip_budget_gb(0.0f, 0u) != 28.0f)
			fail("auto HIP budget with unreported VRAM expected the 28.0 GB fallback");
		if (resolve_auto_hip_budget_gb(10.0f, 16ull * kGiB) != 10.0f)
			fail("explicit hip_vram_budget_gb must override the reported VRAM");
		std::printf("[PASS] auto HIP VRAM budget resolution\n");
	}

	/* Metal working-set budget: explicit GB wins, otherwise 90% of the reported working set, 0 when unknown */
	{
		constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
		if (EngineOptions{}.metal_vram_budget_gb != 0.0f)
			fail("EngineOptions::metal_vram_budget_gb must default to 0 (auto)");
		if (resolve_metal_budget_bytes(8.0f, 16ull * kGiB) != 8'000'000'000ull)
			fail("explicit metal_vram_budget_gb must override the reported working set");
		if (resolve_metal_budget_bytes(8.0f, 0u) != 8'000'000'000ull)
			fail("explicit metal_vram_budget_gb must apply when the device reports no working set");
		if (resolve_metal_budget_bytes(0.0f, 16ull * kGiB) != static_cast<uint64_t>(16.0 * kGiB * 0.90))
			fail("auto Metal budget expected 90% of the recommended working set");
		if (resolve_metal_budget_bytes(0.0f, 0u) != 0u)
			fail("unknown Metal working set expected no budget (0)");
		if (resolve_metal_budget_bytes(std::numeric_limits<float>::quiet_NaN(), 16ull * kGiB) !=
		    static_cast<uint64_t>(16.0 * kGiB * 0.90))
			fail("non-finite metal_vram_budget_gb must fall back to the auto budget");
		if (resolve_metal_budget_bytes(-2.0f, 0u) != 0u)
			fail("negative metal_vram_budget_gb must not become a budget");
		if (resolve_metal_budget_bytes(1e20f, 0u) != std::numeric_limits<uint64_t>::max())
			fail("huge metal_vram_budget_gb must saturate to UINT64_MAX without UB");
		if (resolve_metal_budget_bytes(1e-12f, 0u) != 1u)
			fail("tiny positive metal_vram_budget_gb must clamp to 1 byte rather than disabling preflight");
		if (resolve_metal_budget_bytes(0.0f, 1u) != 1u)
			fail("tiny positive working set must clamp to 1 byte rather than disabling preflight");

		std::string pf_err = "stale";
		if (check_metal_working_set_preflight(10ull * kGiB, 16ull * kGiB, ExecMode::LayerSplit, 12u, 0.0f,
						      &pf_err) != 0 || pf_err != "stale")
			fail("preflight within budget must pass without touching err");
		if (check_metal_working_set_preflight(16ull * kGiB, 16ull * kGiB, ExecMode::SingleMetal, 0u, 0.0f,
						      &pf_err) != 0)
			fail("preflight equal to budget must pass");
		if (check_metal_working_set_preflight(1000ull * kGiB, 0u, ExecMode::SingleMetal, 0u, 0.0f, &pf_err) != 0)
			fail("preflight with an unknown (0) budget must be a no-op");
		if (check_metal_working_set_preflight(1000ull * kGiB, 0u, ExecMode::SingleMetal, 0u, 0.0f, nullptr) != 0)
			fail("unknown-budget preflight must accept a null err");
		if (check_metal_working_set_preflight(40ull * kGiB, 20ull * kGiB, ExecMode::LayerSplit, 12u, 0.0f,
						      &pf_err) != -ENOMEM)
			fail("preflight over budget expected -ENOMEM");
		for (const char *want : {"Metal side needs 40.00 GiB", "budget is 20.00 GiB", "--split-layer",
					 "--expert-ratio", "--context-len", "--metal-vram-budget-gb"}) {
			if (pf_err.find(want) == std::string::npos)
				fail(std::string("preflight message missing '") + want + "': " + pf_err);
		}
		if (check_metal_working_set_preflight(40ull * kGiB, 20ull * kGiB, ExecMode::ExpertSplit, 0u, 0.5f,
						      nullptr) != -ENOMEM)
			fail("preflight over budget expected -ENOMEM with a null err");

		/* --hip-vram-budget-gb accepts 0 (auto); --metal-vram-budget-gb parses the same way */
		auto parse_budget_args = [](std::vector<std::string> args, EngineOptions &out) -> int {
			std::vector<char *> argv;
			argv.reserve(args.size());
			for (auto &a : args)
				argv.push_back(a.data());
			cli::EngineCliState st{};
			for (int i = 1; i < static_cast<int>(argv.size()); i++) {
				const int rc = cli::try_parse_engine_flag(static_cast<int>(argv.size()), argv.data(), i, out, st);
				if (rc <= 0)
					return rc;
			}
			return 1;
		};
		EngineOptions bo{};
		bo.hip_vram_budget_gb   = 5.0f;
		bo.metal_vram_budget_gb = 5.0f;
		if (parse_budget_args({"prog", "--hip-vram-budget-gb", "0", "--metal-vram-budget-gb", "0"}, bo) != 1 ||
		    bo.hip_vram_budget_gb != 0.0f || bo.metal_vram_budget_gb != 0.0f)
			fail("CLI --hip-vram-budget-gb 0 / --metal-vram-budget-gb 0 (auto) parsing failed");
		if (parse_budget_args({"prog", "--hip-vram-budget-gb", "20.5", "--metal-vram-budget-gb", "12"}, bo) != 1 ||
		    bo.hip_vram_budget_gb != 20.5f || bo.metal_vram_budget_gb != 12.0f)
			fail("CLI --hip-vram-budget-gb / --metal-vram-budget-gb value parsing failed");
		EngineOptions bad_bo{};
		if (parse_budget_args({"prog", "--hip-vram-budget-gb", "-1"}, bad_bo) != -1 ||
		    parse_budget_args({"prog", "--metal-vram-budget-gb", "-0.5"}, bad_bo) != -1 ||
		    parse_budget_args({"prog", "--metal-vram-budget-gb", "nan"}, bad_bo) != -1 ||
		    parse_budget_args({"prog", "--metal-vram-budget-gb", "abc"}, bad_bo) != -1 ||
		    parse_budget_args({"prog", "--metal-vram-budget-gb"}, bad_bo) != -1)
			fail("CLI invalid --hip-vram-budget-gb / --metal-vram-budget-gb values must return -1");

		/* EngineOptions validation of metal_vram_budget_gb */
		ScopedFile mo_sf(write_synthetic_qwen4exp(5151u, false));
		EngineOptions mo = base;
		mo.mode       = ExecMode::SingleCpu;
		mo.model_path = mo_sf.path;
		DualGpuEngine mo_eng;
		std::string mo_err;
		for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -1.0f}) {
			mo.metal_vram_budget_gb = bad;
			if (mo_eng.init(mo, &mo_err) != -EINVAL)
				fail("expected -EINVAL for non-finite or negative metal_vram_budget_gb");
		}
		mo.metal_vram_budget_gb = 0.0f;
		if (mo_eng.init(mo, &mo_err) != 0)
			fail("expected metal_vram_budget_gb = 0 (auto) to be accepted: " + mo_err);
		mo_eng.shutdown();

		/* A Metal side larger than the budget fails before any weight is uploaded */
		if (!g_cpu_only) {
			EngineOptions tight = base;
			tight.model_path           = mo_sf.path;
			tight.mode                 = ExecMode::SingleMetal;
			tight.metal_vram_budget_gb = 1e-6f; /* 1 kB */
			mo_err.clear();
			if (mo_eng.init(tight, &mo_err) != -ENOMEM ||
			    mo_err.find("Metal side needs") == std::string::npos ||
			    mo_err.find("--metal-vram-budget-gb") == std::string::npos)
				fail("single-metal over a tiny Metal budget expected -ENOMEM with actionable message: " + mo_err);
			tight.mode         = ExecMode::LayerSplit;
			tight.first_gpu    = GpuChoice::Cpu;
			tight.second_gpu   = GpuChoice::Metal;
			mo_err.clear();
			if (mo_eng.init(tight, &mo_err) != -ENOMEM || mo_err.find("Metal side needs") == std::string::npos)
				fail("layer-split Metal side over a tiny Metal budget expected -ENOMEM: " + mo_err);
			tight.metal_vram_budget_gb = 4096.0f; /* ample: placement proceeds */
			if (mo_eng.init(tight, &mo_err) != 0)
				fail("layer-split Metal side within an ample Metal budget expected success: " + mo_err);
			mo_eng.shutdown();

			/* Speculative MTP draft on Metal must be sized even when target is non-Metal */
			ScopedFile mtp_budget_sf(write_synthetic_qwen35moe(1338u, false, false, true));
			EngineOptions mtp_tight = base;
			mtp_tight.model_path           = mtp_budget_sf.path;
			mtp_tight.mode                 = ExecMode::Speculative;
			mtp_tight.draft_mode           = DraftMode::Mtp;
			mtp_tight.target_gpu           = GpuChoice::Cpu;
			mtp_tight.draft_gpu            = GpuChoice::Metal;
			mtp_tight.metal_vram_budget_gb = 1e-6f;
			mo_err.clear();
			if (mo_eng.init(mtp_tight, &mo_err) != -ENOMEM ||
			    mo_err.find("Metal side needs") == std::string::npos)
				fail("speculative MTP Metal draft over a tiny budget expected -ENOMEM: " + mo_err);
			mtp_tight.metal_vram_budget_gb = 4096.0f;
			if (mo_eng.init(mtp_tight, &mo_err) != 0)
				fail("speculative MTP Metal draft within ample budget expected success: " + mo_err);
			mo_eng.shutdown();

			/* Speculative external draft on Metal must also enforce preflight */
			EngineOptions ext_tight = base;
			ext_tight.model_path           = mo_sf.path;
			ext_tight.draft_model_path     = mo_sf.path;
			ext_tight.mode                 = ExecMode::Speculative;
			ext_tight.draft_mode           = DraftMode::External;
			ext_tight.target_gpu           = GpuChoice::Cpu;
			ext_tight.draft_gpu            = GpuChoice::Metal;
			ext_tight.metal_vram_budget_gb = 1e-6f;
			mo_err.clear();
			if (mo_eng.init(ext_tight, &mo_err) != -ENOMEM ||
			    mo_err.find("Metal side needs") == std::string::npos)
				fail("speculative external Metal draft over a tiny budget expected -ENOMEM: " + mo_err);
		}
		std::printf("[PASS] Metal working-set budget resolution, preflight, and CLI parsing\n");
	}

	/* Fused weight tensors (ffn_gate_up_exps, attn_qkvz, ssm_ba, hc_*_down_inject, ple_scale) + PLE boundary tokens */
	{
		ScopedFile fused_sf(write_synthetic_qwen4exp(5150u, false, true));
		/* Include PLE EOS (1) and image (2) boundary tokens mid-prompt to exercise n-gram masking! */
		const std::vector<int32_t> bnd_prompt = {5, 19, 1, 7, 42, 2, 28, 3, 55};

		EngineOptions fcpu = base;
		fcpu.model_path = fused_sf.path;
		fcpu.mode       = ExecMode::SingleCpu;
		EngineOptions fes = fcpu;
		fes.mode         = ExecMode::ExpertSplit;
		fes.first_gpu    = peer_gpu;
		fes.second_gpu   = GpuChoice::Cpu;
		fes.expert_ratio = 0.375f;
		fes.wire_f32     = true;

		RunStats fcpu_st, fes_st;
		run_engine_or_fail(fcpu, bnd_prompt, fcpu_st, "qwen4exp fused+PLE-boundary SingleCpu");
		RunStats fref_st = fcpu_st;
		float err_fm = 0.0f;
		if (!g_cpu_only) {
			EngineOptions fmtl = fcpu;
			fmtl.mode = ExecMode::SingleMetal;
			run_engine_or_fail(fmtl, bnd_prompt, fref_st, "qwen4exp fused+PLE-boundary SingleMetal");
			err_fm = max_abs_diff(fcpu_st.last_logits, fref_st.last_logits);
			if (!tokens_equal(fcpu_st.generated_ids, fref_st.generated_ids) || err_fm >= 1e-3f)
				fail("qwen4exp fused SingleCpu vs SingleMetal mismatch: " + std::to_string(err_fm));
		}
		run_engine_or_fail(fes, bnd_prompt, fes_st, "qwen4exp fused+PLE-boundary ExpertSplit");
		float err_fe = max_abs_diff(fref_st.last_logits, fes_st.last_logits);
		std::printf("[PASS] qwen4exp fused tensors + PLE boundary tokens: cpu_vs_ref=%.3e es_err=%.3e active=%llu\n",
			    err_fm, err_fe, static_cast<unsigned long long>(fes_st.expert_split_active_layers));
		if (!tokens_equal(fref_st.generated_ids, fes_st.generated_ids) || err_fe >= 1e-3f)
			fail("qwen4exp fused ExpertSplit mismatch: " + std::to_string(err_fe));
		if (fes_st.expert_split_active_layers == 0)
			fail("qwen4exp fused ExpertSplit expected expert_split_active_layers > 0");
	}
}

static void test_auto_placement_and_invalidation()
{
	/* 1. Unit tests for plan_model_fit() layer-split, expert-split, prefill-accel & multi-slot VRAM scaling */
	{
		ScopedFile sf(write_synthetic_qwen35moe(8080u, false));
		GgufFile g;
		ModelConfig cfg;
		std::string err;
		if (g.open(sf.path, &err) != 0 || g.parse_model_config(cfg, &err) != 0)
			fail("auto-placement GGUF open/parse failed: " + err);

		/* Synthetic model with 16 layers and big KV/state footprint to exercise budget limits */
		ModelConfig big_cfg = cfg;
		big_cfg.n_layers       = 16u;
		big_cfg.n_kv_heads     = 16u;
		big_cfg.head_dim       = 256u;
		big_cfg.max_seq_len    = 65536u;
		big_cfg.layer_kinds.assign(16u, LayerKind::FullAttention);
		big_cfg.n_experts      = 16u;

		auto solve_fit_impl = [&](const EngineOptions &opt, bool live,
		                          uint32_t *out_pool) -> FitPlan {
			ModelFootprint fp;
			inspect_model_footprint_store(g, big_cfg, opt.kv_type_k, opt.kv_type_v, fp,
			                              opt.state_format);
			FitRequest req;
			std::string rerr;
			if (build_engine_fit_request(opt, g, big_cfg, req, &rerr) != 0)
				return FitPlan{};
			HardwareProfile hw;
			hw.hip_available = true;
			hw.hip_vram_total_bytes = 32ull * 1024ull * 1024ull * 1024ull;
			hw.hip_vram_free_bytes = hw.hip_vram_total_bytes;
			hw.metal_working_set_bytes = 512ull * 1024ull * 1024ull * 1024ull;
			hw.host_ram_bytes = 512ull * 1024ull * 1024ull * 1024ull;
			return live ? plan_live_explicit_fit(fp, hw, req, out_pool)
			            : plan_model_fit(fp, hw, req);
		};
		auto solve_fit = [&](const EngineOptions &opt) -> FitPlan {
			return solve_fit_impl(opt, false, nullptr);
		};
		auto solve_live_fit = [&](const EngineOptions &opt,
		                          uint32_t *out_pool = nullptr) -> FitPlan {
			return solve_fit_impl(opt, true, out_pool);
		};
		auto worker_count = [&](const FitPlan &p) -> uint32_t {
			if (!p.fits)
				return 0u;
			return static_cast<uint32_t>(std::lround(
				static_cast<double>(p.expert_ratio) * big_cfg.n_experts));
		};

		/* Forward (Hip -> Metal) vs Reverse (Metal -> Hip) under ample uncalibrated budget: 35% BW share on HIP */
		EngineOptions opt_fwd;
		opt_fwd.mode = ExecMode::LayerSplit;
		opt_fwd.first_gpu = GpuChoice::Hip;
		opt_fwd.second_gpu = GpuChoice::Metal;
		opt_fwd.hip_vram_budget_gb = 28.0f;
		opt_fwd.context_len = 512u;
		const FitPlan p_fwd = solve_fit(opt_fwd);
		const uint32_t sp_fwd = p_fwd.split_layer;
		if (!p_fwd.fits || sp_fwd != 6u) /* round(0.35 * 16) = 6 */
			fail("plan_model_fit layer-split fwd ample expected 6, got " +
			     std::to_string(sp_fwd));

		EngineOptions opt_rev = opt_fwd;
		opt_rev.first_gpu  = GpuChoice::Metal;
		opt_rev.second_gpu = GpuChoice::Hip;
		const FitPlan p_rev = solve_fit(opt_rev);
		const uint32_t sp_rev = p_rev.split_layer;
		if (!p_rev.fits || sp_rev != 10u) /* 16 - 6 = 10 tail layers on HIP */
			fail("plan_model_fit layer-split rev ample expected 10, got " +
			     std::to_string(sp_rev));

		/* Tight budget with huge KV context_len: state VRAM must shrink HIP's layer count in BOTH directions */
		EngineOptions opt_tight_fwd = opt_fwd;
		opt_tight_fwd.hip_vram_budget_gb = 1.0f; /* 0.9 GB budget; each FullAttn layer KV @ 32768 = 512 MB! */
		opt_tight_fwd.context_len        = 32768u;
		const FitPlan p_tight_fwd = solve_fit(opt_tight_fwd);
		const uint32_t sp_tight_fwd = p_tight_fwd.split_layer;
		if (!p_tight_fwd.fits || sp_tight_fwd >= sp_fwd)
			fail("plan_model_fit layer-split fwd tight KV budget did not shrink HIP "
			     "layers: " +
			     std::to_string(sp_tight_fwd));

		EngineOptions opt_tight_rev = opt_tight_fwd;
		opt_tight_rev.first_gpu  = GpuChoice::Metal;
		opt_tight_rev.second_gpu = GpuChoice::Hip;
		const FitPlan p_tight_rev = solve_fit(opt_tight_rev);
		const uint32_t sp_tight_rev = p_tight_rev.split_layer;
		if (!p_tight_rev.fits || sp_tight_rev <= sp_rev)
			fail("plan_model_fit layer-split rev tight KV budget did not shrink HIP "
			     "tail layers: " +
			     std::to_string(sp_tight_rev));

		/* ExpertSplit: Metal->Hip ample keeps uncalibrated 35% default; Hip->Metal rejects impossible trunk KV & scales under tight budget */
		EngineOptions exp_fwd;
		exp_fwd.mode = ExecMode::ExpertSplit;
		exp_fwd.first_gpu = GpuChoice::Metal;
		exp_fwd.second_gpu = GpuChoice::Hip;
		exp_fwd.hip_vram_budget_gb = 28.0f;
		exp_fwd.context_len = 512u;
		const uint32_t w_ample = worker_count(solve_fit(exp_fwd));
		if (w_ample != 6u) /* round(0.35 * 16) = 6 */
			fail("plan_model_fit expert-split ample expected 6, got " +
			     std::to_string(w_ample));

		EngineOptions exp_rev_tight = exp_fwd;
		exp_rev_tight.first_gpu          = GpuChoice::Hip;
		exp_rev_tight.second_gpu         = GpuChoice::Metal;
		exp_rev_tight.hip_vram_budget_gb = 1.0f;
		exp_rev_tight.context_len        = 32768u; /* 16 layers * 512 MB KV >> 0.9 GB trunk budget */
		if (solve_fit(exp_rev_tight).fits)
			fail("plan_model_fit expert-split expected impossible trunk KV to reject");

		std::printf("[PASS] plan_model_fit layer/expert split (fwd=%u/%u rev=%u/%u "
		            "w_ample=%u)\n",
		            sp_fwd, sp_tight_fwd, sp_rev, sp_tight_rev, w_ample);

		/* Multi-slot VRAM scaling (max_batch_size = 1 vs 4 vs 8) */
		EngineOptions ms_fwd = opt_fwd;
		ms_fwd.hip_vram_budget_gb = 3.0f; /* 2.70 GB budget; 1-slot KV @ 8192 = 128 MiB/layer */
		ms_fwd.context_len        = 8192u;
		ms_fwd.max_batch_size     = 1u;
		const uint32_t sp_b1 = solve_fit(ms_fwd).split_layer;
		ms_fwd.max_batch_size = 4u;
		const uint32_t sp_b4 = solve_fit(ms_fwd).split_layer;
		ms_fwd.max_batch_size = 8u;
		const uint32_t sp_b8 = solve_fit(ms_fwd).split_layer;
		if (!(sp_b1 == 6u && sp_b4 < sp_b1 && sp_b8 < sp_b4)) {
			fail("plan_model_fit fwd multi-slot scaling expected 6 > sp_b4 > sp_b8, "
			     "got " +
			     std::to_string(sp_b1) + "/" + std::to_string(sp_b4) + "/" +
			     std::to_string(sp_b8));
		}

		/* PrefillDecode honors max_batch_size (fits 1-slot, rejects 8-slot in 3 GB budget) */
		EngineOptions ms_pd = ms_fwd;
		ms_pd.mode           = ExecMode::PrefillDecode;
		ms_pd.prefill_gpu = GpuChoice::Metal;
		ms_pd.decode_gpu = GpuChoice::Hip;
		ms_pd.max_batch_size = 1u;
		const bool pd_fits_1 = solve_fit(ms_pd).fits;
		ms_pd.max_batch_size = 8u;
		const bool pd_fits_8 = solve_fit(ms_pd).fits;
		if (!(pd_fits_1 && !pd_fits_8))
			fail("PrefillDecode should fit 1 slot and reject 8 slots in 3 GB budget");

		/* PrefillAccel: respects budget cap and rejects impossible budget */
		EngineOptions pa_opt = ms_fwd;
		pa_opt.mode = ExecMode::PrefillAccel;
		pa_opt.prefill_gpu = GpuChoice::Metal;
		pa_opt.decode_gpu = GpuChoice::Cpu;
		pa_opt.split_layer = 0u;
		pa_opt.metal_vram_budget_gb = 100.0f;
		const uint32_t k_big = solve_fit(pa_opt).split_layer;
		pa_opt.metal_vram_budget_gb = 1.0f;
		const uint32_t k_small = solve_fit(pa_opt).split_layer;
		pa_opt.metal_vram_budget_gb = 0.001f;
		const FitPlan p_zero = solve_fit(pa_opt);
		if (!(k_big == big_cfg.n_layers - 1u && k_small > 0u && k_small < k_big &&
		      !p_zero.fits)) {
			fail("plan_model_fit prefill-accel scaling mismatch: big=" +
			     std::to_string(k_big) + " small=" + std::to_string(k_small) +
			     " tiny_fits=" + std::to_string(p_zero.fits ? 1 : 0));
		}

		/* Reverse direction (Metal -> Hip): higher batch_size shrinks tail layers on HIP */
		EngineOptions ms_rev = ms_fwd;
		ms_rev.first_gpu  = GpuChoice::Metal;
		ms_rev.second_gpu = GpuChoice::Hip;
		ms_rev.max_batch_size = 1u;
		const uint32_t rev_b1 = solve_fit(ms_rev).split_layer;
		ms_rev.max_batch_size = 4u;
		const uint32_t rev_b4 = solve_fit(ms_rev).split_layer;
		ms_rev.max_batch_size = 8u;
		const uint32_t rev_b8 = solve_fit(ms_rev).split_layer;
		if (!(rev_b1 == 10u && rev_b4 > rev_b1 && rev_b8 > rev_b4)) {
			fail("plan_model_fit rev multi-slot scaling expected 10 < rev_b4 < rev_b8, "
			     "got " +
			     std::to_string(rev_b1) + "/" + std::to_string(rev_b4) + "/" +
			     std::to_string(rev_b8));
		}

		/* ExpertSplit (Hip trunk + Metal worker): strict plan_model_fit rejects 4x8192 (8 GiB > 2.7 GB),
		 * while live explicit fit reduces the auto KV pool and succeeds instead of returning -ENOMEM. */
		EngineOptions ms_exp = exp_rev_tight;
		ms_exp.hip_vram_budget_gb = 3.0f;
		ms_exp.context_len = 8192u;
		ms_exp.max_batch_size = 1u;
		const uint32_t exp_b1 = worker_count(solve_fit(ms_exp));
		ms_exp.max_batch_size = 4u;
		const FitPlan exp_p4 = solve_fit(ms_exp);
		const uint32_t exp_b4 = worker_count(exp_p4);
		if (!(exp_b1 == 6u && !exp_p4.fits && exp_b4 == 0u)) {
			/* At 4 slots @ 8192 ctx across 16 layers, KV alone is 8 GiB > 2.7 GB trunk budget; verify boundary. */
			fail("plan_model_fit expert-split multi-slot mismatch: b1=" +
			     std::to_string(exp_b1) +
			     " b4_fits=" + std::to_string(exp_p4.fits ? 1 : 0));
		}
		uint32_t live_pool_4 = 0u;
		const FitPlan live_p4 = solve_live_fit(ms_exp, &live_pool_4);
		if (!live_p4.fits || live_pool_4 < 8192u || live_pool_4 >= 4u * 8192u) {
			fail("plan_live_explicit_fit expert-split should succeed with reduced auto "
			     "KV pool: fits=" +
			     std::to_string(live_p4.fits ? 1 : 0) +
			     " pool=" + std::to_string(live_pool_4));
		}

		/* Live explicit LayerSplit & PrefillAccel also succeed when 1-slot/reduced pool fits but slots * ctx does not. */
		{
			EngineOptions ls_tight = opt_fwd;
			ls_tight.hip_vram_budget_gb =
				1.0f; /* 0.90 GB usable: 1 layer 1-slot @ 16384 = 256 MiB fits, 4-slot = 1 GiB/layer fails */
			ls_tight.context_len = 16384u;
			ls_tight.max_batch_size = 4u;
			if (solve_fit(ls_tight).fits)
				fail("plan_model_fit tight layer-split expected full 4x16k to "
				     "reject");
			uint32_t ls_pool = 0u;
			const FitPlan ls_live = solve_live_fit(ls_tight, &ls_pool);
			if (!ls_live.fits || ls_pool < 16384u || ls_pool >= 4u * 16384u)
				fail("plan_live_explicit_fit layer-split expected reduced pool "
				     "fit");

			EngineOptions pa_tight = ls_tight;
			pa_tight.mode = ExecMode::PrefillAccel;
			pa_tight.prefill_gpu = GpuChoice::Metal;
			pa_tight.decode_gpu = GpuChoice::Hip;
			pa_tight.hip_vram_budget_gb = 3.0f;
			pa_tight.context_len = 8192u;
			pa_tight.max_batch_size = 4u;
			if (solve_fit(pa_tight).fits)
				fail("plan_model_fit tight prefill-accel expected full 4x8k decode "
				     "to reject");
			uint32_t pa_pool = 0u;
			const FitPlan pa_live = solve_live_fit(pa_tight, &pa_pool);
			if (!pa_live.fits || pa_pool < 8192u || pa_pool >= 4u * 8192u)
				fail("plan_live_explicit_fit prefill-accel expected reduced pool "
				     "fit");
		}

		std::printf("[PASS] multi-slot VRAM scaling (fwd=%u/%u/%u rev=%u/%u/%u exp=%u "
		            "live_pool=%u)\n",
		            sp_b1, sp_b4, sp_b8, rev_b1, rev_b4, rev_b8, exp_b1, live_pool_4);

		/* Stage 2b.4: paged F16 / Q8_0 / Q4_0 + --kv-pool-tokens auto-placement sanity */
		{
			EngineOptions kv_opt = opt_fwd;
			kv_opt.hip_vram_budget_gb = 3.0f; /* 2.70 GB budget */
			kv_opt.context_len        = 8192u;
			kv_opt.max_batch_size     = 8u;   /* F16 KV = 1 GiB/layer -> tight */

			kv_opt.kv_type_k = KvCacheType::F16;
			kv_opt.kv_type_v = KvCacheType::F16;
			const uint32_t sp_f16 = solve_fit(kv_opt).split_layer;

			kv_opt.kv_type_k = KvCacheType::Q8_0;
			kv_opt.kv_type_v = KvCacheType::Q8_0;
			const uint32_t sp_q8 = solve_fit(kv_opt).split_layer;

			kv_opt.kv_type_k = KvCacheType::Q4_0;
			kv_opt.kv_type_v = KvCacheType::Q4_0;
			const uint32_t sp_q4 = solve_fit(kv_opt).split_layer;

			if (!(sp_f16 < sp_q8 && sp_q8 < sp_q4)) {
				fail("paged KV quantization auto-placement expected sp_f16 < sp_q8 < sp_q4, got " +
				     std::to_string(sp_f16) + "/" + std::to_string(sp_q8) + "/" +
				     std::to_string(sp_q4));
			}

			EngineOptions kv_capped = opt_fwd;
			kv_capped.hip_vram_budget_gb = 3.0f;
			kv_capped.context_len        = 8192u;
			kv_capped.max_batch_size     = 8u;
			kv_capped.kv_type_k          = KvCacheType::F16;
			kv_capped.kv_type_v          = KvCacheType::F16;
			kv_capped.kv_pool_tokens     = 8192u; /* cap pool to 1x ctx instead of 8x */
			const uint32_t sp_cap = solve_fit(kv_capped).split_layer;
			if (sp_cap <= sp_f16) {
				fail("explicit tight kv_pool_tokens should fit more HIP layers than full 8x F16: " +
				     std::to_string(sp_cap) + " vs " + std::to_string(sp_f16));
			}

			/* CLI flag parsing for --kv-type, --kv-type-k, --kv-type-v, --kv-pool-tokens */
			KvCacheType parsed{};
			if (!cli::parse_kv_type("f16", parsed) || parsed != KvCacheType::F16 ||
			    !cli::parse_kv_type("bf16", parsed) || parsed != KvCacheType::BF16 ||
			    !cli::parse_kv_type("f8_e4m3", parsed) || parsed != KvCacheType::F8_E4M3 ||
			    !cli::parse_kv_type("fp8", parsed) || parsed != KvCacheType::F8_E4M3 ||
			    !cli::parse_kv_type("q8_0", parsed) || parsed != KvCacheType::Q8_0 ||
			    !cli::parse_kv_type("q4_0", parsed) || parsed != KvCacheType::Q4_0 ||
			    !cli::parse_kv_type("tq4", parsed) || parsed != KvCacheType::TQ4 ||
			    !cli::parse_kv_type("tq3", parsed) || parsed != KvCacheType::TQ3 ||
			    cli::parse_kv_type("fp4", parsed) || cli::parse_kv_type("", parsed)) {
				fail("cli::parse_kv_type validation failed");
			}

			auto parse_args = [](std::vector<std::string> args, EngineOptions &out) -> int {
				std::vector<char *> argv;
				argv.reserve(args.size());
				for (auto &s : args)
					argv.push_back(s.data());
				cli::EngineCliState st{};
				for (int i = 1; i < static_cast<int>(argv.size()); i++) {
					int rc = cli::try_parse_engine_flag(
						static_cast<int>(argv.size()), argv.data(), i, out, st);
					if (rc <= 0)
						return rc;
				}
				return 1;
			};

			EngineOptions o1{};
			if (parse_args({"prog", "--kv-type", "q8_0", "--kv-type-v", "f16", "--kv-pool-tokens", "4096"}, o1) != 1 ||
			    o1.kv_type_k != KvCacheType::Q8_0 || o1.kv_type_v != KvCacheType::F16 ||
			    o1.kv_pool_tokens != 4096u) {
				fail("CLI --kv-type + --kv-type-v + --kv-pool-tokens parsing failed");
			}

			EngineOptions o2{};
			if (parse_args({"prog", "--kv-type-k", "q4_0", "--kv-type", "q8_0"}, o2) != 1 ||
			    o2.kv_type_k != KvCacheType::Q4_0 || o2.kv_type_v != KvCacheType::Q8_0) {
				fail("CLI order-independent --kv-type-k + --kv-type override failed");
			}

			EngineOptions o3{};
			if (parse_args({"prog", "--kv-type", "q4_0", "--kv-type", "f16"}, o3) != 1 ||
			    o3.kv_type_k != KvCacheType::F16 || o3.kv_type_v != KvCacheType::F16) {
				fail("CLI repeated --kv-type last-wins parsing failed");
			}

			EngineOptions obad{};
			if (parse_args({"prog", "--kv-type", "invalid"}, obad) != -1 ||
			    parse_args({"prog", "--kv-type-k", "q5_0"}, obad) != -1 ||
			    parse_args({"prog", "--kv-type-v", "bad"}, obad) != -1 ||
			    parse_args({"prog", "--kv-pool-tokens", "-5"}, obad) != -1) {
				fail("CLI invalid KV flags must return -1");
			}

			/* Reject quantized KV on head_dim % 32 != 0 with -EINVAL */
			ScopedFile odd_sf(write_synthetic_odd_kv_llama(9099u));
			EngineOptions odd_q{};
			odd_q.mode       = ExecMode::SingleCpu;
			odd_q.model_path = odd_sf.path;
			odd_q.kv_type_k  = KvCacheType::Q8_0;
			odd_q.kv_type_v  = KvCacheType::F16;
			DualGpuEngine odd_eng;
			std::string odd_err;
			if (odd_eng.init(odd_q, &odd_err) != -EINVAL)
				fail("DualGpuEngine::init expected -EINVAL for Q8_0 on head_dim % 32 != 0");

			std::printf("[PASS] stage2b4 CLI & paged quant auto-placement (f16=%u q8=%u q4=%u cap=%u)\n",
				    sp_f16, sp_q8, sp_q4, sp_cap);
		}

		/* Explicit --mode layer-split with split_layer = 0: DualGpuEngine::init matches plan_model_fit */
		{
			EngineOptions ls_opt{};
			ls_opt.model_path = sf.path;
			ls_opt.auto_mode = false;
			ls_opt.mode = ExecMode::LayerSplit;
			ls_opt.first_gpu = GpuChoice::Cpu;
			ls_opt.second_gpu = GpuChoice::Cpu;
			ls_opt.split_layer = 0u;
			ls_opt.context_len = 512u;
			ls_opt.max_batch_size = 1u;
			ModelFootprint ls_fp{};
			inspect_model_footprint_store(g, cfg, ls_opt.kv_type_k, ls_opt.kv_type_v,
			                              ls_fp, ls_opt.state_format);
			FitRequest ls_req{};
			std::string ls_err;
			if (build_engine_fit_request(ls_opt, g, cfg, ls_req, &ls_err) != 0)
				fail("build_engine_fit_request failed for layer-split parity: " +
				     ls_err);
			HardwareProfile ls_hw = detect_host_hardware_profile(false, 0u, 0u, 0u, 0u);
			const FitPlan ls_plan = plan_model_fit(ls_fp, ls_hw, ls_req);
			if (!ls_plan.fits || ls_plan.split_layer == 0u ||
			    ls_plan.split_layer >= cfg.n_layers)
				fail("plan_model_fit failed to resolve split_layer for explicit "
				     "LayerSplit");
			DualGpuEngine ls_eng;
			if (ls_eng.init(ls_opt, &ls_err) != 0)
				fail("DualGpuEngine::init failed for explicit LayerSplit "
				     "split_layer=0: " +
				     ls_err);
			if (ls_eng.resolved_split_layer() != ls_plan.split_layer) {
				fail("DualGpuEngine::init split_layer (" +
				     std::to_string(ls_eng.resolved_split_layer()) +
				     ") != plan_model_fit (" + std::to_string(ls_plan.split_layer) +
				     ")");
			}
			ls_eng.shutdown();
			std::printf("[PASS] explicit layer-split split_layer=0 parity "
			            "(split_layer=%u)\n",
			            ls_plan.split_layer);
		}
	}

	/* 2. CpuRefBackend h_nextn_tokens_ invalidation on embed_tokens after final_norm_and_lm_head */
	{
		ScopedFile sf(write_synthetic_qwen35moe(8081u, false));
		GgufFile g;
		ModelConfig cfg;
		if (g.open(sf.path) != 0 || g.parse_model_config(cfg) != 0)
			fail("h_nextn invalidation GGUF open failed");

		auto cpu = create_cpu_backend();
		if (cpu->load_model(g, cfg, 0u, cfg.n_layers, true, true) != 0 ||
		    cpu->alloc_state(32u) != 0)
			fail("h_nextn invalidation cpu load/alloc failed");

		macrdna_metal_ctx_t *mctx = nullptr;
		if (macrdna_metal_ctx_create(&mctx) != 0)
			fail("macrdna_metal_ctx_create failed");

		const size_t elem_bytes = cfg.residual_dim() * sizeof(float);
		const size_t buf_sz = ((elem_bytes + MACRDNA_METAL_PAGE_SIZE - 1u) /
				       MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, buf_sz) != 0 || !raw) {
			macrdna_metal_ctx_destroy(mctx);
			fail("posix_memalign failed");
		}
		macrdna_metal_buf_t *sh = nullptr;
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx, raw, 0u, buf_sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &sh) != 0) {
			std::free(raw);
			macrdna_metal_ctx_destroy(mctx);
			fail("macrdna_metal_buf_wrap failed");
		}
		macrdna_metal_buf_info bi{};
		macrdna_metal_buf_get_info(sh, &bi);

		const int32_t tok_a = 4;
		const int32_t tok_b = 15;
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		if (cpu->embed_tokens(&tok_a, 1u) != 0 ||
		    cpu->run_layer_range(0u, cfg.n_layers, 0u, 1u) != 0 ||
		    cpu->final_norm_and_lm_head(1u, true, logits.data()) != 0 ||
		    cpu->export_mtp_hidden(sh, 0u, 1u, true) != 0) {
			macrdna_metal_buf_destroy(sh);
			macrdna_metal_ctx_destroy(mctx);
			fail("h_nextn step A failed");
		}
		std::vector<float> h_a(cfg.residual_dim());
		std::memcpy(h_a.data(), bi.cpu_ptr, elem_bytes);

		/* Mutate hidden_ with a different token WITHOUT calling final_norm_and_lm_head */
		if (cpu->embed_tokens(&tok_b, 1u) != 0 ||
		    cpu->export_mtp_hidden(sh, 0u, 1u, true) != 0) {
			macrdna_metal_buf_destroy(sh);
			macrdna_metal_ctx_destroy(mctx);
			fail("h_nextn step B failed");
		}
		std::vector<float> h_b(cfg.residual_dim());
		std::memcpy(h_b.data(), bi.cpu_ptr, elem_bytes);

		if (max_abs_diff(h_a, h_b) < 1e-4f) {
			macrdna_metal_buf_destroy(sh);
			macrdna_metal_ctx_destroy(mctx);
			fail("CpuRefBackend export_mtp_hidden returned stale h_nextn_ after embed_tokens!");
		}
		std::printf("[PASS] CpuRefBackend h_nextn_tokens_ invalidated on hidden mutation\n");

		if (!g_cpu_only) {
			auto mtl = create_metal_backend(mctx);
			if (!mtl) {
				macrdna_metal_buf_destroy(sh);
				macrdna_metal_ctx_destroy(mctx);
				fail("create_metal_backend failed");
			}
			ExpertSlice bad_sl{};
			bad_sl.exp_start = 4u;
			bad_sl.exp_end   = 2u;
			if (mtl->load_model(g, cfg, 0u, cfg.n_layers, true, true, bad_sl) != -EINVAL) {
				mtl.reset();
				macrdna_metal_buf_destroy(sh);
				macrdna_metal_ctx_destroy(mctx);
				fail("MetalBackend expected -EINVAL for exp_end < exp_start");
			}
			ModelConfig dense_cfg = cfg;
			dense_cfg.n_experts = 0u;
			ExpertSlice exp_only{};
			exp_only.experts_only = true;
			if (mtl->load_model(g, dense_cfg, 0u, cfg.n_layers, false, false, exp_only) != -EINVAL) {
				mtl.reset();
				macrdna_metal_buf_destroy(sh);
				macrdna_metal_ctx_destroy(mctx);
				fail("MetalBackend expected -EINVAL for experts_only on non-MoE");
			}
			if (mtl->load_model(g, cfg, 0u, cfg.n_layers, true, true) != 0 ||
			    mtl->alloc_state(32u) != 0 || mtl->embed_tokens(&tok_a, 1u) != 0) {
				mtl.reset();
				macrdna_metal_buf_destroy(sh);
				macrdna_metal_ctx_destroy(mctx);
				fail("MetalBackend wire_f32 alignment setup failed");
			}
			uint32_t remote_active = 0u;
			if (mtl->run_layer_split_moe_begin(0u, 0u, 1u, 0u, 2u, sh, 2u, 2048u, true, &remote_active) != -EINVAL ||
			    mtl->run_moe_experts_from_shared(0u, 1u, sh, 2u, 2048u, 4096u, true) != -EINVAL) {
				mtl.reset();
				macrdna_metal_buf_destroy(sh);
				macrdna_metal_ctx_destroy(mctx);
				fail("MetalBackend expected -EINVAL for unaligned wire_f32 MoE offset");
			}
			mtl.reset();
			std::printf("[PASS] MetalBackend slice validation & 4-byte wire_f32 alignment checks\n");
		}

		macrdna_metal_buf_destroy(sh);
		macrdna_metal_ctx_destroy(mctx);
	}
}

/* ---- Grammar-constrained speculative decoding ------------------------------------------------------- */

static std::shared_ptr<const Grammar> schema_grammar_or_fail(const char *schema_json)
{
	JsonValue schema;
	std::string err;
	if (json_parse(schema_json, schema, &err) != 0)
		fail(std::string("bad test schema: ") + err);
	auto g = std::make_shared<Grammar>();
	if (build_json_schema_grammar(schema, *g, &err) != 0)
		fail("schema grammar failed: " + err);
	return g;
}

/* kind ab|xy, n 0..99, ok boolean, tag up to 3 characters: free choices mixed with forced bytes. */
static const char *const kRichSchema =
	R"({"type":"object","properties":{"kind":{"enum":["ab","xy"]},"n":{"type":"integer","minimum":0,"maximum":99},)"
	R"("ok":{"type":"boolean"},"tag":{"type":"string","maxLength":3}},"required":["kind","n","ok","tag"],)"
	R"("additionalProperties":false})";

/* One free choice ('a' or 'x') in an otherwise forced object: {"k":"a"} or {"k":"x"}. */
static const char *const kChoiceSchema =
	R"({"type":"object","properties":{"k":{"enum":["a","x"]}},"required":["k"],"additionalProperties":false})";

static bool rich_output_valid(const std::string &text)
{
	JsonValue j;
	if (json_parse(text, j) != 0 || !j.is_object() || j.as_object().size() != 4u)
		return false;
	const JsonValue *kind = j.find("kind"), *n = j.find("n"), *ok = j.find("ok"), *tag = j.find("tag");
	return kind && kind->is_string() && (kind->as_string() == "ab" || kind->as_string() == "xy") && n &&
	       n->is_int() && n->as_int() >= 0 && n->as_int() <= 99 && ok && ok->is_bool() && tag &&
	       tag->is_string() && tag->as_string().size() <= 3u;
}

struct ConstrainedRun {
	RunStats    stats;
	std::string text; /* generated bytes without the EOS marker */
};

static std::unique_ptr<DualGpuEngine> init_engine_or_fail(const EngineOptions &opts, const std::string &label)
{
	auto eng = std::make_unique<DualGpuEngine>();
	std::string err;
	const int rc = eng->init(opts, &err);
	if (rc != 0)
		fail(label + " init failed (" + std::to_string(rc) + "): " + err);
	return eng;
}

/* temperature < 0 keeps the engine default. A fresh GrammarConstraint guards every request. */
static ConstrainedRun generate_constrained(DualGpuEngine &eng, const std::shared_ptr<const Grammar> &grammar,
					   const std::shared_ptr<const TokenTrie> &trie,
					   const std::vector<int32_t> &prompt, uint32_t max_tokens, uint64_t seed,
					   float temperature, const std::string &label)
{
	GenerateRequest req;
	req.prompt_ids = prompt;
	req.max_tokens = max_tokens;
	req.seed       = seed;
	req.has_seed   = true;
	if (temperature >= 0.0f)
		req.temperature = temperature;
	req.constraint = std::make_shared<GrammarConstraint>(grammar, trie);
	ConstrainedRun run;
	std::string err;
	const int rc = eng.generate(req, run.stats, nullptr, &err);
	if (rc != 0)
		fail(label + " generate failed (" + std::to_string(rc) + "): " + err);
	for (int32_t id : run.stats.generated_ids) {
		if (!eng.tokenizer().is_eos(id))
			run.text += eng.tokenizer().decode_token(id);
	}
	return run;
}

struct ChoiceLogits {
	double a = 0.0;
	double x = 0.0;
};

/* Raw logits of 'a' and 'x' right after {"k":" was generated (the JSON vocabulary spells every byte as one token). */
static ChoiceLogits first_choice_logits(const std::string &model_path, const std::vector<int32_t> &prompt,
					const std::string &label)
{
	EngineOptions o;
	o.model_path         = model_path;
	o.mode               = ExecMode::SingleCpu;
	o.context_len        = 128;
	o.prefill_chunk      = 4;
	o.temperature        = 0.0f;
	o.dump_logits        = true;
	o.prefix_cache_slots = 0u;
	auto eng = init_engine_or_fail(o, label);
	const auto trie = TokenTrie::build(eng->tokenizer());
	const ConstrainedRun run =
		generate_constrained(*eng, schema_grammar_or_fail(kChoiceSchema), trie, prompt, 7u, 1u, 0.0f, label);
	const uint32_t V = eng->config().vocab_size;
	if (run.stats.generated_tokens != 7u || run.stats.last_logits.size() != V)
		fail(label + ": expected 7 generated tokens and one logits row, got " +
		     std::to_string(run.stats.generated_tokens) + " / " + std::to_string(run.stats.last_logits.size()));
	ChoiceLogits out;
	bool have_a = false, have_x = false;
	for (uint32_t id = 0; id < V; id++) {
		const std::string t = eng->tokenizer().decode_token(static_cast<int32_t>(id));
		if (t == "a") {
			out.a  = run.stats.last_logits[id];
			have_a = true;
		} else if (t == "x") {
			out.x  = run.stats.last_logits[id];
			have_x = true;
		}
	}
	if (!have_a || !have_x)
		fail(label + ": vocabulary lacks 'a' or 'x'");
	return out;
}

/*
 * Exactness of constrained Leviathan sampling: wherever the drafter proposes, the speculative sampler must
 * reproduce the target's constrained distribution on the one free choice (the 7th and last generated token).
 * The temperature is picked from the target's logit gap so the distribution is neither saturated nor flat.
 */
static void check_first_choice_distribution(const std::string &label, const EngineOptions &spec_opts,
					    const std::vector<int32_t> &prompt, const ChoiceLogits &target,
					    const ChoiceLogits *drafter, int runs)
{
	const double delta = target.a - target.x;
	const double temp  = std::clamp(std::fabs(delta), 0.25, 8.0);
	const double p_a   = 1.0 / (1.0 + std::exp(-delta / temp));
	if (drafter) {
		const double q_a = 1.0 / (1.0 + std::exp(-(drafter->a - drafter->x) / temp));
		if (std::fabs(p_a - q_a) < 0.2)
			fail(label + ": drafter and target agree on the free choice, so this check could not tell a wrong "
				     "sampler apart (p=" + std::to_string(p_a) + " q=" + std::to_string(q_a) + ")");
	}

	auto eng = init_engine_or_fail(spec_opts, label);
	const auto trie    = TokenTrie::build(eng->tokenizer());
	const auto grammar = schema_grammar_or_fail(kChoiceSchema);
	int      picked_a = 0;
	uint64_t drafted  = 0u;
	for (int i = 0; i < runs; i++) {
		const ConstrainedRun run = generate_constrained(*eng, grammar, trie, prompt, 7u, 1000u + static_cast<uint64_t>(i),
								static_cast<float>(temp), label);
		if (run.text == "{\"k\":\"a")
			picked_a++;
		else if (run.text != "{\"k\":\"x")
			fail(label + ": output outside the schema: " + run.text);
		drafted += run.stats.spec_drafted;
	}
	const double freq  = static_cast<double>(picked_a) / runs;
	const double sigma = std::sqrt(p_a * (1.0 - p_a) / runs);
	if (drafted == 0u)
		fail(label + ": no draft token was verified");
	if (std::fabs(freq - p_a) > 4.0 * sigma + 0.01)
		fail(label + ": speculative sampling picked 'a' in " + std::to_string(freq) +
		     " of the runs, the target's constrained distribution says " + std::to_string(p_a));
	std::printf("[PASS] %s: P(a)=%.3f over %d runs vs exact %.3f (T=%.2f drafted=%llu)\n", label.c_str(), freq,
		    runs, p_a, temp, static_cast<unsigned long long>(drafted));
}

enum class SpecSuite { All, External, Mtp };

static void test_constrained_speculative_parity(SpecSuite which = SpecSuite::All)
{
	const bool run_ext = (which == SpecSuite::All || which == SpecSuite::External);
	const bool run_mtp = (which == SpecSuite::All || which == SpecSuite::Mtp);
	ScopedFile target_sf(run_ext ? write_synthetic_qwen35(GgmlType::Q4_K, 777u, false, true)
	                             : std::string());
	/* Head-flipped drafter: proposes the least likely legal token wherever the grammar leaves a choice. */
	ScopedFile flipped_sf(run_ext ? write_synthetic_qwen35(GgmlType::Q4_K, 777u, true, true)
	                              : std::string());
	ScopedFile mtp_sf(run_mtp ? write_synthetic_qwen35moe(1337u, false, false, true)
	                          : std::string());
	const std::vector<int32_t> prompt = {3, 17, 29, 8, 52, 11, 44};
	const GpuChoice peer_gpu = g_cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;
	const auto rich = schema_grammar_or_fail(kRichSchema);

	struct Config {
		const char        *label;
		const std::string *model;
		const std::string *drafter; /* external drafter model; null = the model's native MTP head */
		uint32_t           draft_tokens;
		bool               drafter_is_target;
		bool               eos_mid_window; /* exact drafter: the EOS must fall inside a draft window, not end it */
		int                choice_runs;    /* samples of the free-choice distribution check */
		bool enabled;
	};
	const Config configs[] = {
		{"external exact drafter", &target_sf.path, &target_sf.path, 3u, true, false, 0,
	         run_ext},
		{"external exact drafter, EOS inside a window", &target_sf.path, &target_sf.path,
	         5u, true, true, 0, run_ext},
		{"external perturbed drafter", &target_sf.path, &flipped_sf.path, 4u, false, false,
	         400, run_ext},
		{"native MTP", &mtp_sf.path, nullptr, 3u, false, false, 150, run_mtp},
	};

	for (const Config &c : configs) {
		if (!c.enabled)
			continue;
		EngineOptions base;
		base.model_path         = *c.model;
		base.context_len        = 128;
		base.max_tokens         = 64;
		base.prefill_chunk      = 4;
		base.temperature        = 0.0f;
		base.top_k              = 0;    /* sample the whole masked distribution: no top-k / top-p cut */
		base.top_p              = 1.0f;
		base.prefix_cache_slots = 0u;
		EngineOptions ref_opts = base;
		ref_opts.mode = g_cpu_only ? ExecMode::SingleCpu : ExecMode::SingleMetal;
		EngineOptions spec_opts = base;
		spec_opts.mode         = ExecMode::Speculative;
		spec_opts.draft_gpu    = GpuChoice::Cpu;
		spec_opts.target_gpu   = peer_gpu;
		spec_opts.draft_tokens = c.draft_tokens;
		spec_opts.draft_mode   = c.drafter ? DraftMode::External : DraftMode::Mtp;
		if (c.drafter)
			spec_opts.draft_model_path = *c.drafter;
		const std::string label = std::string("constrained speculative (") + c.label + ")";

		/* temp 0: speculation must emit the non-speculative constrained tokens, byte for byte. */
		ConstrainedRun ref;
		std::shared_ptr<const TokenTrie> trie;
		{
			auto ref_eng = init_engine_or_fail(ref_opts, label + " reference");
			trie = TokenTrie::build(ref_eng->tokenizer());
			ref  = generate_constrained(*ref_eng, rich, trie, prompt, 64u, 1u, 0.0f, label + " reference");
			ref_eng->shutdown();
		}
		if (!rich_output_valid(ref.text))
			fail(label + ": reference output outside the schema: " + ref.text);

		auto eng = init_engine_or_fail(spec_opts, label);
		const ConstrainedRun greedy = generate_constrained(*eng, rich, trie, prompt, 64u, 1u, 0.0f, label);
		if (greedy.stats.generated_ids != ref.stats.generated_ids)
			fail(label + " temp 0 tokens differ from the non-speculative constrained run: '" + greedy.text +
			     "' vs '" + ref.text + "'");
		const std::string accepted_of_drafted = std::to_string(greedy.stats.spec_accepted) + "/" +
							std::to_string(greedy.stats.spec_drafted);
		if (greedy.stats.spec_rounds == 0u || greedy.stats.spec_drafted == 0u)
			fail(label + ": a constrained request must take the speculative path (rounds=" +
			     std::to_string(greedy.stats.spec_rounds) + " accepted/drafted=" + accepted_of_drafted + ")");
		if (c.drafter_is_target && greedy.stats.spec_accepted != greedy.stats.spec_drafted)
			fail(label + ": an exact drafter must be accepted every time (" + accepted_of_drafted + ")");
		if (c.drafter_is_target) {
			/*
			 * Every exact draft is accepted, so the round sizes show where the EOS fell: an EOS draft short of
			 * the window end must end that window, an EOS bonus leaves every round full.
			 */
			const uint32_t K = c.draft_tokens;
			const uint32_t r = static_cast<uint32_t>((greedy.stats.generated_ids.size() - 1u) % (K + 1u));
			const bool eos_mid_window = (r != 0u && r != K);
			if (eos_mid_window != c.eos_mid_window)
				fail(label + ": the " + std::to_string(greedy.stats.generated_ids.size()) +
				     "-token output no longer places the EOS as this case expects; pick another draft_tokens");
			const bool shortened =
				greedy.stats.spec_drafted < static_cast<uint64_t>(K) * greedy.stats.spec_rounds;
			if (shortened != eos_mid_window)
				fail(label + ": drafting must stop right after an EOS draft and only then (accepted/drafted=" +
				     accepted_of_drafted + " rounds=" + std::to_string(greedy.stats.spec_rounds) + ")");
		}
		if (c.drafter && !c.drafter_is_target &&
		    (greedy.stats.spec_accepted == 0u || greedy.stats.spec_accepted >= greedy.stats.spec_drafted))
			fail(label + ": expected forced choices accepted and free choices rejected (" + accepted_of_drafted + ")");
		std::printf("[PASS] %s temp=0: %zu tokens equal the non-speculative run, rounds=%llu accepted/drafted=%s\n",
			    label.c_str(), greedy.stats.generated_ids.size(),
			    static_cast<unsigned long long>(greedy.stats.spec_rounds), accepted_of_drafted.c_str());

		/* temp 0.8: every sampled sequence still parses and satisfies the schema; the seed fixes the stream. */
		uint64_t drafted = 0u, accepted = 0u;
		std::vector<int32_t> seed1_ids;
		for (uint64_t seed = 1u; seed <= 8u; seed++) {
			const ConstrainedRun run = generate_constrained(*eng, rich, trie, prompt, 64u, seed, 0.8f, label);
			if (!rich_output_valid(run.text))
				fail(label + " temp 0.8 seed " + std::to_string(seed) + " left the schema: " + run.text);
			drafted += run.stats.spec_drafted;
			accepted += run.stats.spec_accepted;
			if (seed == 1u)
				seed1_ids = run.stats.generated_ids;
		}
		if (drafted == 0u || accepted == 0u)
			fail(label + " temp 0.8 expected drafted > 0 and accepted > 0 (" + std::to_string(accepted) + "/" +
			     std::to_string(drafted) + ")");
		if (generate_constrained(*eng, rich, trie, prompt, 64u, 1u, 0.8f, label).stats.generated_ids != seed1_ids)
			fail(label + " temp 0.8 must replay the same tokens for the same seed");
		std::printf("[PASS] %s temp=0.8: 8 seeds valid, drafted=%llu accepted=%llu\n", label.c_str(),
			    static_cast<unsigned long long>(drafted), static_cast<unsigned long long>(accepted));
		eng->shutdown();

		/* An exact drafter proposes the target's own distribution, so only the others can expose a biased sampler. */
		if (!c.drafter_is_target) {
			const ChoiceLogits target_logits = first_choice_logits(*c.model, prompt, label + " target logits");
			ChoiceLogits drafter_logits;
			if (c.drafter)
				drafter_logits = first_choice_logits(*c.drafter, prompt, label + " drafter logits");
			check_first_choice_distribution(label + " first choice", spec_opts, prompt, target_logits,
							c.drafter ? &drafter_logits : nullptr, c.choice_runs);
		}
	}
}

static bool probe_live_hip_if_enabled()
{
	if (g_cpu_only || (!g_try_hip && !g_require_hip))
		return false;
	const char *hip_lib = std::getenv("CINDER_HIP_LIB");
	const char *hsaco = std::getenv("CINDER_HSACO");
	auto probe = create_hip_backend(hip_lib ? hip_lib : "", hsaco ? hsaco : "");
	if (!probe) {
		if (g_require_hip)
			fail("CINDER_REQUIRE_HIP=1 set but no live R9700 HIP device is available");
		std::printf("[SKIP] R9700 HIP parity checks (no live R9700 attached)\n");
		return false;
	}
	return true;
}
struct SwaParityModelSpec {
	std::string arch;
	std::string tag;
	uint32_t n_layers = 2u;
	uint32_t d_model = 128u;
	uint32_t d_ff = 128u;
	uint32_t n_heads = 4u;
	uint32_t n_kv = 2u;
	uint32_t head_dim = 32u;
	uint32_t vocab = 64u;
	uint32_t seed = 900u;
	GgmlType qtype = GgmlType::Q8_0;
	uint32_t sliding_window = 0u;
	std::vector<uint32_t> layer_windows;
	bool yarn_rope = false;
	bool has_qk_norm = false;
	uint32_t n_experts = 0u;
	uint32_t n_experts_used = 0u;
};

static std::string write_synthetic_swa_or_moe_gguf(const SwaParityModelSpec &sp)
{
	std::mt19937 rng(sp.seed);
	SyntheticGgufWriter w;
	const std::string p = sp.arch + ".";

	w.add_string("general.architecture", sp.arch);
	w.add_u32(p + "block_count", sp.n_layers);
	w.add_u32(p + "embedding_length", sp.d_model);
	if (sp.n_experts > 0u) {
		w.add_u32(p + "expert_count", sp.n_experts);
		w.add_u32(p + "expert_used_count", sp.n_experts_used);
		w.add_u32(p + "expert_feed_forward_length", sp.d_ff);
	} else {
		w.add_u32(p + "feed_forward_length", sp.d_ff);
	}
	w.add_u32(p + "attention.head_count", sp.n_heads);
	w.add_u32(p + "attention.head_count_kv", sp.n_kv);
	w.add_u32(p + "attention.key_length", sp.head_dim);
	w.add_u32(p + "context_length", 256u);
	w.add_f32(p + "attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32(p + "rope.freq_base", sp.yarn_rope ? 1000000.0f : 10000.0f);
	if (!sp.layer_windows.empty())
		w.add_u32_array(p + "attention.sliding_window", sp.layer_windows);
	else if (sp.sliding_window > 0u)
		w.add_u32(p + "attention.sliding_window", sp.sliding_window);
	if (sp.yarn_rope) {
		w.add_string(p + "rope.scaling.type", "yarn");
		w.add_f32(p + "rope.scaling.factor", 4.0f);
		w.add_u32(p + "rope.scaling.original_context_length", 64u);
		w.add_f32(p + "rope.scaling.yarn_log_multiplier", 0.1f);
	}
	w.add_string("tokenizer.ggml.model", "gpt2");
	w.add_string_array("tokenizer.ggml.tokens", make_vocab(sp.vocab));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	const float s = 1.0f / std::sqrt(static_cast<float>(sp.d_model));
	w.add_matrix_quant("token_embd.weight", sp.d_model, sp.vocab, sp.qtype,
	                   rand_vec(rng, sp.d_model * sp.vocab, 0.25f));
	w.add_tensor_f32("output_norm.weight", {sp.d_model}, norm_vec(rng, sp.d_model));
	w.add_matrix_quant("output.weight", sp.d_model, sp.vocab, sp.qtype,
	                   rand_vec(rng, sp.d_model * sp.vocab, s * 1.5f));

	for (uint32_t l = 0u; l < sp.n_layers; l++) {
		const std::string blk = "blk." + std::to_string(l) + ".";
		w.add_tensor_f32(blk + "attn_norm.weight", {sp.d_model}, norm_vec(rng, sp.d_model));
		w.add_tensor_f32(blk + "ffn_norm.weight", {sp.d_model}, norm_vec(rng, sp.d_model));
		w.add_matrix_quant(blk + "attn_q.weight", sp.d_model, sp.n_heads * sp.head_dim,
		                   sp.qtype,
		                   rand_vec(rng, sp.d_model * sp.n_heads * sp.head_dim, s));
		w.add_matrix_quant(blk + "attn_k.weight", sp.d_model, sp.n_kv * sp.head_dim,
		                   sp.qtype, rand_vec(rng, sp.d_model * sp.n_kv * sp.head_dim, s));
		w.add_matrix_quant(blk + "attn_v.weight", sp.d_model, sp.n_kv * sp.head_dim,
		                   sp.qtype, rand_vec(rng, sp.d_model * sp.n_kv * sp.head_dim, s));
		w.add_matrix_quant(blk + "attn_output.weight", sp.n_heads * sp.head_dim, sp.d_model,
		                   sp.qtype,
		                   rand_vec(rng, sp.n_heads * sp.head_dim * sp.d_model, s));
		if (sp.has_qk_norm) {
			w.add_tensor_f32(blk + "attn_q_norm.weight", {sp.head_dim},
			                 norm_vec(rng, sp.head_dim));
			w.add_tensor_f32(blk + "attn_k_norm.weight", {sp.head_dim},
			                 norm_vec(rng, sp.head_dim));
		}
		if (sp.n_experts > 0u) {
			w.add_matrix_quant(blk + "ffn_gate_inp.weight", sp.d_model, sp.n_experts,
			                   GgmlType::F32,
			                   rand_vec(rng, sp.d_model * sp.n_experts, 0.25f));
			w.add_tensor_3d_quant(
				blk + "ffn_gate_exps.weight", sp.d_model, sp.d_ff, sp.n_experts,
				sp.qtype, rand_vec(rng, sp.d_model * sp.d_ff * sp.n_experts, s));
			w.add_tensor_3d_quant(
				blk + "ffn_up_exps.weight", sp.d_model, sp.d_ff, sp.n_experts,
				sp.qtype, rand_vec(rng, sp.d_model * sp.d_ff * sp.n_experts, s));
			w.add_tensor_3d_quant(
				blk + "ffn_down_exps.weight", sp.d_ff, sp.d_model, sp.n_experts,
				sp.qtype,
				rand_vec(rng, sp.d_ff * sp.d_model * sp.n_experts, s * 1.5f));
		} else {
			w.add_matrix_quant(blk + "ffn_gate.weight", sp.d_model, sp.d_ff, sp.qtype,
			                   rand_vec(rng, sp.d_model * sp.d_ff, s));
			w.add_matrix_quant(blk + "ffn_up.weight", sp.d_model, sp.d_ff, sp.qtype,
			                   rand_vec(rng, sp.d_model * sp.d_ff, s));
			w.add_matrix_quant(blk + "ffn_down.weight", sp.d_ff, sp.d_model, sp.qtype,
			                   rand_vec(rng, sp.d_ff * sp.d_model, s * 1.5f));
		}
	}

	std::string path = next_temp_gguf_path(sp.tag + "_" + std::to_string(sp.seed));
	if (!w.write(path))
		fail("failed writing synthetic GGUF: " + path);
	return path;
}

static void test_swa_rope_mistral_and_qwen3moe_parity()
{
	const bool use_hip = probe_live_hip_if_enabled();
	const GpuChoice peer_gpu = g_cpu_only ? GpuChoice::Cpu : GpuChoice::Metal;

	auto make_prompt = [](uint32_t len, uint32_t stride) {
		std::vector<int32_t> p(len);
		for (uint32_t i = 0u; i < len; i++)
			p[i] = static_cast<int32_t>(2u + ((i * stride + 5u) % 60u));
		return p;
	};

	auto verify_case = [&](const SwaParityModelSpec &sp, const std::vector<int32_t> &prompt,
	                       uint32_t prefill_chunk, uint32_t split_layer,
	                       bool check_expert_split) {
		ScopedFile sf(write_synthetic_swa_or_moe_gguf(sp));

		EngineOptions base{};
		base.model_path = sf.path;
		base.context_len = 256u;
		base.max_tokens = 6u;
		base.prefill_chunk = prefill_chunk;
		base.prefill_chunk_explicit = true;
		base.temperature = 0.0f;
		base.dump_logits = true;
		base.prefix_cache_slots = 0u;

		EngineOptions cpu_opts = base;
		cpu_opts.mode = ExecMode::SingleCpu;
		RunStats cpu_st{};
		run_engine_or_fail(cpu_opts, prompt, cpu_st, sp.tag + " SingleCpu");

		RunStats ref_st = cpu_st;
		if (!g_cpu_only) {
			EngineOptions mtl_opts = base;
			mtl_opts.mode = ExecMode::SingleMetal;
			run_engine_or_fail(mtl_opts, prompt, ref_st, sp.tag + " SingleMetal");
			const float err_m = max_abs_diff(cpu_st.last_logits, ref_st.last_logits);
			std::printf("[PASS] %s SingleCpu vs SingleMetal: max_logit_err=%.3e "
			            "seq=%zu+%u\n",
			            sp.tag.c_str(), err_m, prompt.size(), ref_st.generated_tokens);
			if (!tokens_equal(cpu_st.generated_ids, ref_st.generated_ids) ||
			    err_m >= 2e-3f)
				fail(sp.tag + " SingleCpu vs SingleMetal mismatch: " +
				     std::to_string(err_m));
		}

		/* LayerSplit (wire FP32 & FP16) across Cpu + peer_gpu */
		for (bool wire_f32 : {true, false}) {
			EngineOptions ls = base;
			ls.mode = ExecMode::LayerSplit;
			ls.split_layer = split_layer;
			ls.first_gpu = GpuChoice::Cpu;
			ls.second_gpu = peer_gpu;
			ls.wire_f32 = wire_f32;
			RunStats ls_st{};
			run_engine_or_fail(
				ls, prompt, ls_st,
				sp.tag + (wire_f32 ? " LayerSplit(f32)" : " LayerSplit(f16)"));
			const float err_ls = max_abs_diff(ref_st.last_logits, ls_st.last_logits);
			const float tol = wire_f32 ? 2e-3f : 8e-3f;
			if (!tokens_equal(ref_st.generated_ids, ls_st.generated_ids) ||
			    err_ls >= tol)
				fail(sp.tag + " LayerSplit mismatch: " + std::to_string(err_ls));
			if (ls_st.handoff_count == 0u)
				fail(sp.tag + " LayerSplit expected handoff_count > 0");
		}
		std::printf("[PASS] %s LayerSplit(Cpu+%s, f32/f16)\n", sp.tag.c_str(),
		            g_cpu_only ? "Cpu" : "Metal");

		/* PrefillDecode (both directions, exercising SWA ring state transfer past 3*W) */
		for (int dir = 0; dir < 2; dir++) {
			EngineOptions pd = base;
			pd.mode = ExecMode::PrefillDecode;
			pd.prefill_gpu = (dir == 0) ? GpuChoice::Cpu : peer_gpu;
			pd.decode_gpu = (dir == 0) ? peer_gpu : GpuChoice::Cpu;
			RunStats pd_st{};
			run_engine_or_fail(
				pd, prompt, pd_st,
				sp.tag + (dir == 0 ? " PD(Cpu->peer)" : " PD(peer->Cpu)"));
			const float err_pd = max_abs_diff(ref_st.last_logits, pd_st.last_logits);
			if (!tokens_equal(ref_st.generated_ids, pd_st.generated_ids) ||
			    err_pd >= 2e-3f)
				fail(sp.tag + " PrefillDecode mismatch: " + std::to_string(err_pd));
			if (pd_st.state_transfer_bytes == 0u)
				fail(sp.tag + " PrefillDecode expected state_transfer_bytes > 0");
		}
		std::printf("[PASS] %s PrefillDecode(Cpu<->%s)\n", sp.tag.c_str(),
		            g_cpu_only ? "Cpu" : "Metal");

		if (check_expert_split) {
			EngineOptions es = base;
			es.mode = ExecMode::ExpertSplit;
			es.first_gpu = peer_gpu;
			es.second_gpu = GpuChoice::Cpu;
			es.wire_f32 = true;
			RunStats es_st{};
			run_engine_or_fail(es, prompt, es_st, sp.tag + " ExpertSplit");
			const float err_es = max_abs_diff(ref_st.last_logits, es_st.last_logits);
			if (!tokens_equal(ref_st.generated_ids, es_st.generated_ids) ||
			    err_es >= 2e-3f)
				fail(sp.tag + " ExpertSplit mismatch: " + std::to_string(err_es));
			if (es_st.expert_split_active_layers == 0u)
				fail(sp.tag + " ExpertSplit expected active layers > 0");
			std::printf("[PASS] %s ExpertSplit(%s+Cpu): max_logit_err=%.3e\n",
			            sp.tag.c_str(), g_cpu_only ? "Cpu" : "Metal", err_es);
		}

		if (use_hip) {
			EngineOptions hip_opts = base;
			hip_opts.mode = ExecMode::SingleHip;
			RunStats hip_st{};
			run_engine_or_fail(hip_opts, prompt, hip_st, sp.tag + " SingleHip");
			const float err_h = max_abs_diff(cpu_st.last_logits, hip_st.last_logits);
			if (!tokens_equal(cpu_st.generated_ids, hip_st.generated_ids) ||
			    err_h >= 2e-3f)
				fail(sp.tag +
				     " SingleHip vs SingleCpu mismatch: " + std::to_string(err_h));

			EngineOptions ls_mh = base;
			ls_mh.mode = ExecMode::LayerSplit;
			ls_mh.split_layer = split_layer;
			ls_mh.first_gpu = GpuChoice::Metal;
			ls_mh.second_gpu = GpuChoice::Hip;
			ls_mh.wire_f32 = true;
			RunStats ls_mh_st{};
			run_engine_or_fail(ls_mh, prompt, ls_mh_st,
			                   sp.tag + " LayerSplit(Metal+Hip)");
			const float err_mh = max_abs_diff(cpu_st.last_logits, ls_mh_st.last_logits);
			if (!tokens_equal(cpu_st.generated_ids, ls_mh_st.generated_ids) ||
			    err_mh >= 2e-3f)
				fail(sp.tag +
				     " LayerSplit(Metal+Hip) mismatch: " + std::to_string(err_mh));

			EngineOptions pd_hm = base;
			pd_hm.mode = ExecMode::PrefillDecode;
			pd_hm.prefill_gpu = GpuChoice::Hip;
			pd_hm.decode_gpu = GpuChoice::Metal;
			RunStats pd_hm_st{};
			run_engine_or_fail(pd_hm, prompt, pd_hm_st,
			                   sp.tag + " PrefillDecode(Hip->Metal)");
			const float err_hm = max_abs_diff(cpu_st.last_logits, pd_hm_st.last_logits);
			if (!tokens_equal(cpu_st.generated_ids, pd_hm_st.generated_ids) ||
			    err_hm >= 2e-3f)
				fail(sp.tag + " PrefillDecode(Hip->Metal) mismatch: " +
				     std::to_string(err_hm));
			if (pd_hm_st.state_transfer_bytes == 0u)
				fail(sp.tag + " PrefillDecode(Hip->Metal) expected "
				              "state_transfer_bytes > 0");
			std::printf("[PASS] %s R9700 HIP parity (SingleHip=%.3e, LayerSplit=%.3e, "
			            "PD=%.3e)\n",
			            sp.tag.c_str(), err_h, err_mh, err_hm);
		}
	};

	/* 1. Mistral pure-SWA ring wraparound: W = 16, prompt = 59 (> 3 * W = 48), chunk = 12 */
	{
		SwaParityModelSpec sp{};
		sp.arch = "mistral3";
		sp.tag = "mistral_swa_ring";
		sp.n_layers = 2u;
		sp.sliding_window = 16u;
		sp.seed = 9101u;
		verify_case(sp, make_prompt(59u, 7u), 12u, 1u, false);
	}

	/* 2. Ministral hybrid SWA + Full + YaRN: layers = {16, 16, 0, 16}, prompt = 55 (> 3 * W) */
	{
		SwaParityModelSpec sp{};
		sp.arch = "ministral3";
		sp.tag = "ministral_hybrid_yarn";
		sp.n_layers = 4u;
		sp.layer_windows = {16u, 16u, 0u, 16u};
		sp.yarn_rope = true;
		sp.seed = 9102u;
		verify_case(sp, make_prompt(55u, 11u), 16u, 2u, false);
	}

	/* 3. Mixtral MoE (llama GGUF with expert_count + sliding_window = 16, prompt = 53 > 3 * W) */
	{
		SwaParityModelSpec sp{};
		sp.arch = "llama";
		sp.tag = "mixtral_moe_swa";
		sp.n_layers = 2u;
		sp.sliding_window = 16u;
		sp.n_experts = 4u;
		sp.n_experts_used = 2u;
		sp.seed = 9103u;
		verify_case(sp, make_prompt(53u, 13u), 16u, 1u, true);
	}

	/* 4. Qwen3-MoE GGUF (general.architecture = "qwen3moe", QK-norm + NeoX RoPE + MoE) */
	{
		SwaParityModelSpec sp{};
		sp.arch = "qwen3moe";
		sp.tag = "qwen3moe_gguf";
		sp.n_layers = 2u;
		sp.has_qk_norm = true;
		sp.n_experts = 4u;
		sp.n_experts_used = 2u;
		sp.seed = 9104u;
		verify_case(sp, make_prompt(24u, 5u), 8u, 1u, true);
	}
}

} /* namespace */

int main(int argc, char **argv)
{
	g_try_hip = env_enabled("CINDER_TEST_HIP");
	g_require_hip = env_enabled("CINDER_REQUIRE_HIP");
	std::string suite = "all";
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0) {
			g_cpu_only = true;
		} else if (std::strcmp(argv[i], "--hip") == 0) {
			g_try_hip = true;
		} else if (std::strncmp(argv[i], "--suite=", 8) == 0) {
			suite = argv[i] + 8;
		} else if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
			suite = argv[++i];
		} else {
			std::fprintf(stderr, "FAIL: unknown argument '%s'\n", argv[i]);
			return 1;
		}
	}
	if (suite != "all" && suite != "core" && suite != "spec-ext" && suite != "spec-mtp") {
		std::fprintf(stderr,
		             "FAIL: unknown --suite '%s' (expected all|core|spec-ext|spec-mtp)\n",
		             suite.c_str());
		return 1;
	}
	const bool run_core = (suite == "all" || suite == "core");
	try {
		if (run_core) {
			test_qwen3_all_quants();
			test_llama_and_qwen2_arches();
			test_qwen35_hybrid_all_modes();
			test_hardening_and_telemetry();
			test_qwen35moe_all_modes();
		}
		if (suite == "all")
			test_constrained_speculative_parity(SpecSuite::All);
		else if (suite == "spec-ext")
			test_constrained_speculative_parity(SpecSuite::External);
		else if (suite == "spec-mtp")
			test_constrained_speculative_parity(SpecSuite::Mtp);
		if (run_core) {
			test_qwen4exp_all_modes();
			test_auto_placement_and_invalidation();
			test_swa_rope_mistral_and_qwen3moe_parity();
		}
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL: %s\n", e.what());
		return 1;
	}
	std::printf("test_engine_parity (%s): ALL TESTS PASSED\n", suite.c_str());
	return 0;
}
