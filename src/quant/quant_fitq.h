/*
 * Cinder: engine/quant_fitq.h
 *
 * Native FITQ v1.0 (WeightFormat::Fitq) format contract, 7-code trellis decoder
 * (t2, t2p5, t3 SyAv; t3p5, t4, t5, t6 split-trellis Q2/Q3), general power-of-2
 * Sylvester Hadamard transform (rot_in 1..4096, rot_out 1..128), bundle
 * validator, and CPU QuantCpuOps reference oracle.
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_H
#define CINDER_ENGINE_QUANT_FITQ_H

#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cstdint>
#include <string_view>

namespace cinder {

enum class FitqKind : uint32_t {
	Packed    = 0u, /* 16x16 row-major trellis tiles (t2..t6) + s_row + opt sign_in + opt out_signs */
	Plain8    = 1u, /* [R, K] row-major u8 (q = u - 128) + s_row + opt sign_in + opt out_signs */
	Int8Row   = 2u, /* [R, d] unrotated u8 lookup table + fp16 scale[R] */
	PackedRow = 3u, /* [R, d] unrotated trellis lookup table (d % 32 == 0) + fp16 scale[R] */
};

enum class FitqCode : uint32_t {
	None = 0u, /* Plain8 / Int8Row */
	T2   = 1u, /* SyAv, L=32, kS=8,  W=16, c256=32347 */
	T2p5 = 2u, /* SyAv, L=32, kS=10, W=20, c256=32347 */
	T3   = 3u, /* SyAv, L=32, kS=12, W=24, c256=32347 */
	T3p5 = 4u, /* Q2,   L=24, kS_c=6, f=2, sc=1, delta=4, W=28 (12+16), c256=5376 */
	T4   = 5u, /* Q3,   L=32, kS_c=8, f=2, sc=1, delta=4, W=32 (16+16), c256=7296 */
	T5   = 6u, /* Q3,   L=32, kS_c=8, f=3, sc=4, delta=7, W=40 (16+24), c256=29312 */
	T6   = 7u, /* Q3,   L=32, kS_c=8, f=4, sc=4, delta=3, W=48 (16+32), c256=28800 */
};

inline constexpr uint32_t kFitqTileDim         = 16u;
inline constexpr uint32_t kFitqMaxRotInLog2    = 12u; /* rot_in <= 4096 */
inline constexpr uint32_t kFitqMaxRotOutLog2   = 7u;  /* rot_out <= 128 */

/*
 * format_flags bitfield (all bits >= 16 reserved, must be 0):
 *   bits  0..2  : FitqKind (0..3)
 *   bits  3..5  : FitqCode (0..7)
 *   bits  6..9  : rot_in_log2  (0..12 => rot_in  = 1u << rot_in_log2)
 *   bits 10..12 : rot_out_log2 (0..7  => rot_out = 1u << rot_out_log2)
 *   bit  13     : kFitqFlagHasSignIn
 *   bit  14     : kFitqFlagHasOutSigns
 *   bit  15     : kFitqFlagMixedExpert (3D MoE plane 0 prefixes each expert with FitqExpertMeta)
 */
inline constexpr uint32_t kFitqKindMask        = 0x7u;
inline constexpr uint32_t kFitqCodeShift       = 3u;
inline constexpr uint32_t kFitqCodeMask        = 0x7u << kFitqCodeShift;
inline constexpr uint32_t kFitqRotInShift      = 6u;
inline constexpr uint32_t kFitqRotInMask       = 0xFu << kFitqRotInShift;
inline constexpr uint32_t kFitqRotOutShift     = 10u;
inline constexpr uint32_t kFitqRotOutMask      = 0x7u << kFitqRotOutShift;
inline constexpr uint32_t kFitqFlagHasSignIn   = 1u << 13;
inline constexpr uint32_t kFitqFlagHasOutSigns = 1u << 14;
inline constexpr uint32_t kFitqFlagMixedExpert = 1u << 15;
inline constexpr uint32_t kFitqKnownFlagsMask  = 0xFFFFu;

/*
 * 16-byte inline header placed at byte 0 of each expert's plane-0 slice when
 * kFitqFlagMixedExpert is set (supports heterogeneous per-expert code/kind/unit
 * within one 3D MoE layer while keeping kMaxWeightPlanes == 4 and uniform
 * expert_stride across core engine upload/slicing paths).
 */
struct alignas(16) FitqExpertMeta {
	uint32_t flags;         /* per-expert non-mixed FitqKind|FitqCode|rot_in|rot_out|HasSignIn|HasOutSigns */
	uint32_t unit_f32_bits; /* exact FP32 bit pattern of expert's unit (0x3F800000 for Plain8) */
	uint32_t payload_bytes; /* payload bytes immediately following this 16-byte header */
	uint32_t w_words;       /* W u32 words per tile for Packed, 0 for Plain8 */
};
static_assert(sizeof(FitqExpertMeta) == 16u, "FitqExpertMeta must be 16 bytes");

struct FitqCodeSpec {
	FitqCode    code;
	const char *name;
	uint32_t    bits_half; /* 2 * bpw: 4, 5, 6, 7, 8, 10, 12 */
	uint32_t    L;
	uint32_t    kS;
	uint32_t    W;
	int32_t     centre256; /* centre c = centre256 / 256.0f */
	uint32_t    kS_c;      /* 0 for monolithic SyAv */
	uint32_t    f_bits;    /* 0 for monolithic SyAv; 2, 3, or 4 for split-trellis */
	uint32_t    is_q2;     /* 1 for Q2 (t3p5), 0 for Q3 (t4, t5, t6) */
	uint32_t    sc;
	uint32_t    delta;
};

/* Normative FITQ v1.0 SWAR multipliers (FORMAT.md §6.2, §6.3) */
inline constexpr uint32_t kFitqSyavK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
inline constexpr uint32_t kFitqK0[4]    = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kFitqK1[4]    = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

const FitqCodeSpec *fitq_code_spec(FitqCode code);
const FitqCodeSpec *fitq_code_spec_by_name(std::string_view name);

inline FitqKind fitq_kind_from_flags(uint32_t flags)
{
	return static_cast<FitqKind>(flags & kFitqKindMask);
}

inline FitqCode fitq_code_from_flags(uint32_t flags)
{
	return static_cast<FitqCode>((flags & kFitqCodeMask) >> kFitqCodeShift);
}

inline uint32_t fitq_rot_in_log2(uint32_t flags)
{
	return (flags & kFitqRotInMask) >> kFitqRotInShift;
}

inline uint32_t fitq_rot_out_log2(uint32_t flags)
{
	return (flags & kFitqRotOutMask) >> kFitqRotOutShift;
}

inline uint32_t fitq_rot_in(uint32_t flags)
{
	return 1u << fitq_rot_in_log2(flags);
}

inline uint32_t fitq_rot_out(uint32_t flags)
{
	return 1u << fitq_rot_out_log2(flags);
}

inline bool fitq_has_sign_in(uint32_t flags)
{
	return (flags & kFitqFlagHasSignIn) != 0u;
}

inline bool fitq_has_out_signs(uint32_t flags)
{
	return (flags & kFitqFlagHasOutSigns) != 0u;
}

inline bool fitq_is_mixed_expert(uint32_t flags)
{
	return (flags & kFitqFlagMixedExpert) != 0u;
}

inline uint32_t fitq_pack_flags(FitqKind kind,
				FitqCode code,
				uint32_t rot_in_log2,
				uint32_t rot_out_log2,
				bool has_sign_in,
				bool has_out_signs,
				bool mixed_expert = false)
{
	return (static_cast<uint32_t>(kind) & 0x7u) |
	       ((static_cast<uint32_t>(code) & 0x7u) << kFitqCodeShift) |
	       ((rot_in_log2 & 0xFu) << kFitqRotInShift) |
	       ((rot_out_log2 & 0x7u) << kFitqRotOutShift) |
	       (has_sign_in ? kFitqFlagHasSignIn : 0u) |
	       (has_out_signs ? kFitqFlagHasOutSigns : 0u) |
	       (mixed_expert ? kFitqFlagMixedExpert : 0u);
}

inline uint64_t fitq_pack_meta0(uint32_t unit_f32_bits, uint32_t words_param)
{
	return static_cast<uint64_t>(unit_f32_bits) |
	       (static_cast<uint64_t>(words_param) << 32);
}

inline uint32_t fitq_meta0_unit_bits(uint64_t meta0)
{
	return static_cast<uint32_t>(meta0 & 0xFFFFFFFFu);
}

inline uint32_t fitq_meta0_words(uint64_t meta0)
{
	return static_cast<uint32_t>(meta0 >> 32);
}

bool     fitq_flags_valid(uint32_t flags);
uint32_t fitq_expected_n_planes(uint32_t flags);
uint32_t fitq_sign_in_plane(uint32_t flags);   /* returns kMaxWeightPlanes if absent */
uint32_t fitq_out_signs_plane(uint32_t flags); /* returns kMaxWeightPlanes if absent */

uint32_t fitq_packedrow_row_words(const FitqCodeSpec &spec, uint32_t d);
int      fitq_check_pad_bits(const FitqCodeSpec &spec, const uint32_t *w, uint32_t nvals);
void     fitq_decode_ring(const FitqCodeSpec &spec, const uint32_t *w, uint32_t nvals, uint8_t *q_out);
void     fitq_decode_tile(const FitqCodeSpec &spec, const uint32_t *w, uint8_t q_out[256]);
float    fitq_unit_from_bits(uint32_t bits);
bool     fitq_unit_bits_valid(uint32_t bits);

/* General orthonormal Sylvester Walsh-Hadamard transform (block power of 2 in 1..4096, divides n). */
void fitq_fwht(float *v, uint64_t n, uint32_t block);
void fitq_fwht_f64(double *v, uint64_t n, uint32_t block);
void fitq_apply_signs(float *v, const uint32_t *sign_bits, uint64_t n);
void fitq_apply_signs_f64(double *v, const uint32_t *sign_bits, uint64_t n);

int fitq_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert);

int fitq_unwrap_expert_compute_bundle(const WeightBundle &storage_1exp, uint64_t K, uint64_t R,
                                      WeightBundle &out_2d);

void fitq_plan_rows(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                    uint64_t n_rows, WeightSlicePlan &out);

/*
 * Shared host-side FITQ weight geometry and launch-planning primitives consumed
 * identically by Metal (engine/metal_quant_fitq.mm) and HIP (engine/hip_quant_fitq.cpp)
 * so validation, rotation sizing, chunking, and MoE fusion policies stay in lockstep.
 */
struct FitqGeom {
	uint32_t K         = 0u;
	uint32_t R         = 0u;
	FitqKind kind      = FitqKind::Packed;
	FitqCode code      = FitqCode::None;
	uint32_t rot_in    = 1u;
	uint32_t rot_out   = 1u;
	uint32_t w_words   = 0u; /* W (u32 words per 256-val tile/piece) for Packed & PackedRow */
	uint32_t row_words = 0u; /* S (u32 words per row) for PackedRow */
	float    unit_f32  = 1.0f;
	bool     is_mixed  = false;
	uint32_t si_plane  = kMaxWeightPlanes;
	uint32_t so_plane  = kMaxWeightPlanes;
	uint32_t so_phase  = 0u;
};

struct FitqMoeGateUpPlan {
	bool need_rot_in = false;
	bool share_rot   = false;
	bool fuse_swiglu = false;
};

void              fitq_fill_geom(const WeightBundle &wb, uint32_t K, uint32_t R, FitqGeom &g);
uint32_t          fitq_max_mixed_rot_in(uint32_t K);
void              fitq_rotate_in_launch_cfg(bool is_mixed,
					    uint32_t rot_in,
					    uint32_t K,
					    uint32_t &out_threads,
					    uint32_t &out_sh_bytes,
					    uint32_t min_sh_bytes = 0u);
uint32_t          fitq_moe_rotate_grid_x(const FitqGeom &g, uint32_t K);
uint32_t          fitq_gemv_16row_threads(uint32_t K, uint32_t tgs_x, uint32_t tgs_y);
uint32_t          fitq_prefill_chunk_cap(uint32_t n_tokens, uint64_t max_toks, uint32_t align_tile);
FitqMoeGateUpPlan fitq_moe_gate_up_plan(const FitqGeom &gg,
					const FitqGeom &ug,
					bool fused_gate_up,
					bool same_si_buf);

const QuantCpuOps &fitq_cpu_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_FITQ_H */
