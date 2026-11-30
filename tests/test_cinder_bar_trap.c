/*
 * Offline tests for the unified ARM64 BAR Fault Trap module:
 *   1. Pure in-process ARM64 instruction decoding & emulation across all
 *      instruction families (unsigned/signed GP, LDUR/STUR, [Xn,Xm] reg-offset
 *      + option validation, pre/post writeback + unsigned wraparound, FP/LR/XZR,
 *      STP/LDP/STNP/LDNP/LDPSW, LDAR/STLR/LDAPR, ARMv8.4 LDAPUR/STLUR,
 *      SIMD B/H/S/D/Q single & S/D/Q pair + V31, error non-advance & non-writeback).
 *   2. Bounded extent checks (cinder_bar_emulate_insn_bounded & offset wraparound),
 *      negative decoder rejection (LDTR/STTR, MTE STG/STZG/LDG, STGP), and
 *      ucontext validation (NULL ucontext, NULL uc_mcontext, zero/unaligned PC).
 *   3. Live macOS arm64 PROT_NONE SIGSEGV trapping with real compiler-generated
 *      scalar, signed, atomic, and NEON memcpy accesses + prior-handler chaining,
 *      live Instruction-Abort & bounded OOB span chaining,
 *      cinder_bar_trap_unregister_ctx(), and multi-threaded register/unregister
 *      + live PROT_NONE fault & UAF-drain stress.
 */

#include "cinder_bar_trap.h"

#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
		g_failures++; \
		return; \
	} \
} while (0)

/* ------------------------------------------------------------------------- */
/* Fake in-memory BAR MMIO adapter                                           */
/* ------------------------------------------------------------------------- */

#define FAKE_BAR_BYTES 4096u

struct fake_bar {
	uint8_t      mem[FAKE_BAR_BYTES];
	uint32_t     expected_bar;
	_Atomic uint64_t reads;
	_Atomic uint64_t writes;
	int          fail_after; /* >= 0: fail once (reads+writes) >= fail_after */
};

static int fake_mmio(void *ctx, uint32_t bar, uint64_t offset,
		     uint32_t width, bool is_write, uint64_t *val)
{
	struct fake_bar *fb = (struct fake_bar *)ctx;
	if (!fb || !val || bar != fb->expected_bar)
		return -1;
	if (width != 1u && width != 2u && width != 4u && width != 8u)
		return -1;
	if (offset > FAKE_BAR_BYTES || width > FAKE_BAR_BYTES - offset)
		return -1;
	uint64_t total_ops = atomic_load_explicit(&fb->reads, memory_order_relaxed) +
			     atomic_load_explicit(&fb->writes, memory_order_relaxed);
	if (fb->fail_after >= 0 && (int)total_ops >= fb->fail_after)
		return -1;

	if (is_write) {
		memcpy(fb->mem + offset, val, width);
		atomic_fetch_add_explicit(&fb->writes, 1u, memory_order_relaxed);
	} else {
		uint64_t tmp = 0;
		memcpy(&tmp, fb->mem + offset, width);
		*val = tmp;
		atomic_fetch_add_explicit(&fb->reads, 1u, memory_order_relaxed);
	}
	return 0;
}

/* Helpers to assemble exact ARM64 load/store encodings */
static uint32_t enc_single_uimm(unsigned size, unsigned v, unsigned opc,
				unsigned imm12, unsigned rn, unsigned rt)
{
	return (size << 30) | (0x39u << 24) | (v << 26) | (opc << 22) |
	       ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}

static uint32_t enc_single_idx(unsigned size, unsigned v, unsigned opc,
			       int imm9, unsigned idx_bits, unsigned rn, unsigned rt)
{
	return (size << 30) | (0x38u << 24) | (v << 26) | (opc << 22) |
	       (((uint32_t)imm9 & 0x1FFu) << 12) | ((idx_bits & 3u) << 10) |
	       ((rn & 31u) << 5) | (rt & 31u);
}

static uint32_t enc_single_reg(unsigned size, unsigned v, unsigned opc,
			       unsigned rm, unsigned option, unsigned s,
			       unsigned rn, unsigned rt)
{
	return (size << 30) | (0x38u << 24) | (v << 26) | (opc << 22) |
	       (1u << 21) | ((rm & 31u) << 16) | ((option & 7u) << 13) |
	       ((s & 1u) << 12) | (2u << 10) | ((rn & 31u) << 5) | (rt & 31u);
}

static uint32_t enc_rcpc2(unsigned size, unsigned opc, int imm9,
			  unsigned rn, unsigned rt)
{
	return (size << 30) | 0x19000000u | ((opc & 3u) << 22) |
	       (((uint32_t)imm9 & 0x1FFu) << 12) | ((rn & 31u) << 5) | (rt & 31u);
}

static uint32_t enc_pair(unsigned opc, unsigned v, unsigned mode, unsigned l,
			 int imm7, unsigned rt2, unsigned rn, unsigned rt)
{
	return (opc << 30) | (0x28u << 24) | (v << 26) | ((mode & 3u) << 23) |
	       ((l & 1u) << 22) | (((uint32_t)imm7 & 0x7Fu) << 15) |
	       ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}

static uint32_t enc_ldar_stlr(unsigned size, unsigned l, unsigned rn, unsigned rt)
{
	return (size << 30) | 0x089FFC00u | ((l & 1u) << 22) |
	       ((rn & 31u) << 5) | (rt & 31u);
}

static uint32_t enc_ldapr(unsigned size, unsigned rn, unsigned rt)
{
	return (size << 30) | 0x38BFC000u | ((rn & 31u) << 5) | (rt & 31u);
}

/* ------------------------------------------------------------------------- */
/* Test 1: GP single-register (uimm, LDUR/STUR, [Xn,Xm], FP/LR/XZR, wb)      */
/* ------------------------------------------------------------------------- */

static void test_gp_single(void)
{
	struct fake_bar fb = { .expected_bar = 0, .fail_after = -1 };
	struct cinder_arm64_state st;
	memset(&st, 0, sizeof(st));
	st.pc = 0x1000;

	/* STRB/STRH/STR W/STR X */
	st.x[1] = 0x80u;
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 0, 0, 0, 2, 1), 0, 0x10, &st, fake_mmio, &fb), "STRB");
	CHECK(st.pc == 0x1004 && fb.mem[0x10] == 0x80u, "STRB effect");

	st.x[1] = 0x8001u;
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(1, 0, 0, 0, 2, 1), 0, 0x12, &st, fake_mmio, &fb), "STRH");

	st.x[1] = 0x80000005u;
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(2, 0, 0, 0, 2, 1), 0, 0x14, &st, fake_mmio, &fb), "STR W");

	st.x[1] = 0x1122334455667788ULL;
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 0, 0, 0, 2, 1), 0, 0x18, &st, fake_mmio, &fb), "STR X");

	/* Unsigned loads zero-extend */
	st.x[3] = ~0ULL;
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 0, 1, 0, 2, 3), 0, 0x10, &st, fake_mmio, &fb), "LDRB");
	CHECK(st.x[3] == 0x80ULL, "LDRB zero-ext");

	/* Signed loads: LDRSB X / LDRSB W / LDRSH X / LDRSH W / LDRSW X */
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 0, 2, 0, 2, 4), 0, 0x10, &st, fake_mmio, &fb), "LDRSB X");
	CHECK(st.x[4] == 0xFFFFFFFFFFFFFF80ULL, "LDRSB X sign-ext 64");

	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 0, 3, 0, 2, 5), 0, 0x10, &st, fake_mmio, &fb), "LDRSB W");
	CHECK(st.x[5] == 0x00000000FFFFFF80ULL, "LDRSB W sign-ext 32");

	CHECK(cinder_bar_emulate_insn(enc_single_uimm(1, 0, 2, 0, 2, 6), 0, 0x12, &st, fake_mmio, &fb), "LDRSH X");
	CHECK(st.x[6] == 0xFFFFFFFFFFFF8001ULL, "LDRSH X sign-ext 64");

	CHECK(cinder_bar_emulate_insn(enc_single_uimm(1, 0, 3, 0, 2, 7), 0, 0x12, &st, fake_mmio, &fb), "LDRSH W");
	CHECK(st.x[7] == 0x00000000FFFF8001ULL, "LDRSH W sign-ext 32");

	CHECK(cinder_bar_emulate_insn(enc_single_uimm(2, 0, 2, 0, 2, 8), 0, 0x14, &st, fake_mmio, &fb), "LDRSW X");
	CHECK(st.x[8] == 0xFFFFFFFF80000005ULL, "LDRSW X sign-ext 64");

	/* LDUR / STUR (unscaled imm9, idx_bits == 0, no writeback) */
	st.x[12] = 0xAABBCCDDEEFF0011ULL;
	st.x[13] = 0x6000;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(3, 0, 0, -16, 0, 13, 12), 0, 0x20, &st, fake_mmio, &fb), "STUR X");
	CHECK(st.x[13] == 0x6000, "STUR X does not mutate base");
	CHECK(cinder_bar_emulate_insn(enc_single_idx(3, 0, 1, -16, 0, 13, 14), 0, 0x20, &st, fake_mmio, &fb), "LDUR X");
	CHECK(st.x[14] == 0xAABBCCDDEEFF0011ULL && st.x[13] == 0x6000, "LDUR X match & no wb");
	CHECK(cinder_bar_emulate_insn(enc_single_idx(0, 0, 2, 7, 0, 13, 15), 0, 0x10, &st, fake_mmio, &fb), "LDURSB X");
	CHECK(st.x[15] == 0xFFFFFFFFFFFFFF80ULL, "LDURSB X sign-ext");

	/* Register-offset [Xn, Xm]: valid option bits (bit 14 == 1: 010, 011, 110, 111) */
	const unsigned valid_opts[4] = { 2u, 3u, 6u, 7u };
	for (unsigned i = 0; i < 4u; i++) {
		st.x[16] = 0x1234000000000000ULL | i;
		CHECK(cinder_bar_emulate_insn(enc_single_reg(3, 0, 0, 4, valid_opts[i], 0, 2, 16),
					      0, 0x30, &st, fake_mmio, &fb), "STR [Xn,Xm] valid option");
		st.x[17] = 0;
		CHECK(cinder_bar_emulate_insn(enc_single_reg(3, 0, 1, 4, valid_opts[i], 1, 2, 17),
					      0, 0x30, &st, fake_mmio, &fb), "LDR [Xn,Xm] valid option");
		CHECK(st.x[17] == st.x[16], "LDR [Xn,Xm] value match");
	}

	/* Register-offset [Xn, Xm]: invalid option encodings (bit 14 == 0: 000, 001, 100, 101) rejected */
	const unsigned invalid_opts[4] = { 0u, 1u, 4u, 5u };
	for (unsigned i = 0; i < 4u; i++) {
		uint64_t pc_b = st.pc;
		uint64_t ops_b = atomic_load(&fb.reads) + atomic_load(&fb.writes);
		CHECK(!cinder_bar_emulate_insn(enc_single_reg(3, 0, 1, 4, invalid_opts[i], 0, 2, 17),
					       0, 0x30, &st, fake_mmio, &fb), "invalid reg-offset option rejected");
		CHECK(st.pc == pc_b && (atomic_load(&fb.reads) + atomic_load(&fb.writes)) == ops_b,
		      "invalid reg-offset no PC advance / no MMIO");
	}

	/* Post-index (+8) and pre-index (-4) writeback on Rn (including SP=31) */
	st.x[10] = 0x5000;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(3, 0, 1, 8, 1, 10, 9), 0, 0x18, &st, fake_mmio, &fb), "LDR X post");
	CHECK(st.x[9] == 0x1122334455667788ULL && st.x[10] == 0x5008, "post-index wb");

	st.sp = 0x9000;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(2, 0, 1, -4, 3, 31, 11), 0, 0x14, &st, fake_mmio, &fb), "LDR W pre SP");
	CHECK(st.x[11] == 0x80000005ULL && st.sp == 0x8FFC, "pre-index wb on SP");

	/* Pre/post-index unsigned wraparound (must not trigger UBSan signed overflow) */
	st.x[18] = 0xFFFFFFFFFFFFFFFCULL;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(3, 0, 1, 8, 1, 18, 9), 0, 0x18, &st, fake_mmio, &fb), "post-index wrap+");
	CHECK(st.x[18] == 4ULL, "post-index unsigned wrap+");
	CHECK(cinder_bar_emulate_insn(enc_single_idx(3, 0, 1, -8, 3, 18, 9), 0, 0x18, &st, fake_mmio, &fb), "pre-index wrap-");
	CHECK(st.x[18] == 0xFFFFFFFFFFFFFFFCULL, "pre-index unsigned wrap-");

	/* FP (x29), LR (x30), and XZR (31) loads */
	st.x[28] = 0x5555555555555555ULL;
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 0, 1, 0, 2, 29), 0, 0x18, &st, fake_mmio, &fb), "LDR FP");
	CHECK(st.fp == 0x1122334455667788ULL && st.x[28] == 0x5555555555555555ULL, "LDR FP exact");
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 0, 1, 0, 2, 30), 0, 0x20, &st, fake_mmio, &fb), "LDR LR");
	CHECK(st.lr == 0xAABBCCDDEEFF0011ULL, "LDR LR exact");

	struct cinder_arm64_state snap = st;
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 0, 1, 0, 2, 31), 0, 0x18, &st, fake_mmio, &fb), "LDR XZR");
	CHECK(st.pc == snap.pc + 4u, "LDR XZR advances PC");
	CHECK(memcmp(st.x, snap.x, sizeof(st.x)) == 0 && st.fp == snap.fp &&
	      st.lr == snap.lr && st.sp == snap.sp, "LDR XZR does not corrupt st.x/fp/lr/sp");

	/* XZR store writes zero without reading SP */
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 0, 0, 0, 2, 31), 0, 0x18, &st, fake_mmio, &fb), "STR XZR");
	uint64_t zero = 1;
	memcpy(&zero, fb.mem + 0x18, 8);
	CHECK(zero == 0, "STR XZR wrote 0");

	/* PRFM (size=3, V=0, opc=2) must be rejected */
	uint64_t pc_before = st.pc;
	CHECK(!cinder_bar_emulate_insn(enc_single_uimm(3, 0, 2, 0, 2, 0), 0, 0x18, &st, fake_mmio, &fb), "PRFM rejected");
	CHECK(st.pc == pc_before, "PC unchanged on PRFM");
}

/* ------------------------------------------------------------------------- */
/* Test 2: GP Pairs (STP/LDP/STNP/LDNP/LDPSW) and Atomics (LDAR/LDAPR/RCPC2) */
/* ------------------------------------------------------------------------- */

static void test_gp_pairs_and_atomics(void)
{
	struct fake_bar fb = { .expected_bar = 2, .fail_after = -1 };
	struct cinder_arm64_state st;
	memset(&st, 0, sizeof(st));
	st.pc = 0x2000;

	/* STP X1, X2, [X3], #16 (post-index imm7=2 -> +16) */
	st.x[1] = 0xAAAABBBBCCCCDDDDULL;
	st.x[2] = 0x1111222233334444ULL;
	st.x[3] = 0x4000;
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 0, 1, 0, 2, 2, 3, 1), 2, 0x40, &st, fake_mmio, &fb), "STP X post");
	CHECK(st.x[3] == 0x4010, "STP X post wb");

	/* LDP X4, X5, [X3, #-16]! (pre-index imm7=-2 -> -16) */
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 0, 3, 1, -2, 5, 3, 4), 2, 0x40, &st, fake_mmio, &fb), "LDP X pre");
	CHECK(st.x[4] == st.x[1] && st.x[5] == st.x[2] && st.x[3] == 0x4000, "LDP X values & wb");

	/* STNP / LDNP (non-temporal pair, mode == 0, no writeback) for X and W */
	st.x[11] = 0x0102030405060708ULL;
	st.x[12] = 0xF1F2F3F4F5F6F7F8ULL;
	st.x[3]  = 0x4500;
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 0, 0, 0, 1, 12, 3, 11), 2, 0x50, &st, fake_mmio, &fb), "STNP X");
	CHECK(st.x[3] == 0x4500, "STNP X no wb");
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 0, 0, 1, 1, 14, 3, 13), 2, 0x50, &st, fake_mmio, &fb), "LDNP X");
	CHECK(st.x[13] == st.x[11] && st.x[14] == st.x[12] && st.x[3] == 0x4500, "LDNP X match & no wb");

	st.x[15] = 0xDEADBEEFULL;
	st.x[16] = 0x87654321ULL;
	CHECK(cinder_bar_emulate_insn(enc_pair(0, 0, 0, 0, 0, 16, 3, 15), 2, 0x70, &st, fake_mmio, &fb), "STNP W");
	st.x[17] = ~0ULL;
	st.x[18] = ~0ULL;
	CHECK(cinder_bar_emulate_insn(enc_pair(0, 0, 0, 1, 0, 18, 3, 17), 2, 0x70, &st, fake_mmio, &fb), "LDNP W");
	CHECK(st.x[17] == 0xDEADBEEFULL && st.x[18] == 0x87654321ULL, "LDNP W zero-ext match");

	/* LDPSW (signed 32-bit pair load) + reject non-temporal LDPSW (mode=0) */
	int32_t pair32[2] = { -12345, 6789 };
	memcpy(fb.mem + 0x60, pair32, sizeof(pair32));
	CHECK(cinder_bar_emulate_insn(enc_pair(1, 0, 2, 1, 0, 7, 3, 6), 2, 0x60, &st, fake_mmio, &fb), "LDPSW");
	CHECK((int64_t)st.x[6] == -12345 && (int64_t)st.x[7] == 6789, "LDPSW sign-ext");
	CHECK(!cinder_bar_emulate_insn(enc_pair(1, 0, 0, 1, 0, 7, 3, 6), 2, 0x60, &st, fake_mmio, &fb),
	      "non-temporal LDPSW rejected");

	/* STLR + LDAR + LDAPR */
	st.x[8] = 0xCAFEBABE12345678ULL;
	CHECK(cinder_bar_emulate_insn(enc_ldar_stlr(3, 0, 3, 8), 2, 0x80, &st, fake_mmio, &fb), "STLR X");
	CHECK(cinder_bar_emulate_insn(enc_ldar_stlr(3, 1, 3, 9), 2, 0x80, &st, fake_mmio, &fb), "LDAR X");
	CHECK(st.x[9] == st.x[8], "LDAR X match");
	CHECK(cinder_bar_emulate_insn(enc_ldapr(2, 3, 10), 2, 0x80, &st, fake_mmio, &fb), "LDAPR W");
	CHECK(st.x[10] == 0x12345678ULL, "LDAPR W match");

	/* ARMv8.4 RCPC2: STLUR / LDAPUR / LDAPURSB / LDAPURSH / LDAPURSW */
	st.x[19] = 0x90u;
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(0, 0, 4, 3, 19), 2, 0x90, &st, fake_mmio, &fb), "STLURB");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(0, 1, 4, 3, 20), 2, 0x90, &st, fake_mmio, &fb), "LDAPURB");
	CHECK(st.x[20] == 0x90ULL, "LDAPURB zero-ext");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(0, 2, -4, 3, 21), 2, 0x90, &st, fake_mmio, &fb), "LDAPURSB X");
	CHECK(st.x[21] == 0xFFFFFFFFFFFFFF90ULL, "LDAPURSB X sign-ext 64");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(0, 3, -4, 3, 22), 2, 0x90, &st, fake_mmio, &fb), "LDAPURSB W");
	CHECK(st.x[22] == 0x00000000FFFFFF90ULL, "LDAPURSB W sign-ext 32");

	st.x[19] = 0x8002u;
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(1, 0, 8, 3, 19), 2, 0x92, &st, fake_mmio, &fb), "STLURH");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(1, 1, 8, 3, 20), 2, 0x92, &st, fake_mmio, &fb), "LDAPURH");
	CHECK(st.x[20] == 0x8002ULL, "LDAPURH zero-ext");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(1, 2, 8, 3, 21), 2, 0x92, &st, fake_mmio, &fb), "LDAPURSH X");
	CHECK(st.x[21] == 0xFFFFFFFFFFFF8002ULL, "LDAPURSH X sign-ext 64");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(1, 3, 8, 3, 22), 2, 0x92, &st, fake_mmio, &fb), "LDAPURSH W");
	CHECK(st.x[22] == 0x00000000FFFF8002ULL, "LDAPURSH W sign-ext 32");

	st.x[19] = 0x80000009u;
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(2, 0, 12, 3, 19), 2, 0x94, &st, fake_mmio, &fb), "STLUR W");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(2, 1, 12, 3, 20), 2, 0x94, &st, fake_mmio, &fb), "LDAPUR W");
	CHECK(st.x[20] == 0x80000009ULL, "LDAPUR W zero-ext");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(2, 2, 12, 3, 21), 2, 0x94, &st, fake_mmio, &fb), "LDAPURSW X");
	CHECK(st.x[21] == 0xFFFFFFFF80000009ULL, "LDAPURSW X sign-ext 64");

	st.x[19] = 0xFEDCBA9876543210ULL;
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(3, 0, -8, 3, 19), 2, 0x98, &st, fake_mmio, &fb), "STLUR X");
	CHECK(cinder_bar_emulate_insn(enc_rcpc2(3, 1, -8, 3, 20), 2, 0x98, &st, fake_mmio, &fb), "LDAPUR X");
	CHECK(st.x[20] == 0xFEDCBA9876543210ULL, "LDAPUR X match");

	/* Unallocated RCPC2 encodings (size=2 opc=3, size=3 opc=2, size=3 opc=3) rejected */
	uint64_t pc_b = st.pc;
	uint64_t ops_b = atomic_load(&fb.reads) + atomic_load(&fb.writes);
	CHECK(!cinder_bar_emulate_insn(enc_rcpc2(2, 3, 0, 3, 20), 2, 0x98, &st, fake_mmio, &fb), "RCPC2 s=2 opc=3 rejected");
	CHECK(!cinder_bar_emulate_insn(enc_rcpc2(3, 2, 0, 3, 20), 2, 0x98, &st, fake_mmio, &fb), "RCPC2 s=3 opc=2 rejected");
	CHECK(!cinder_bar_emulate_insn(enc_rcpc2(3, 3, 0, 3, 20), 2, 0x98, &st, fake_mmio, &fb), "RCPC2 s=3 opc=3 rejected");
	CHECK(st.pc == pc_b && (atomic_load(&fb.reads) + atomic_load(&fb.writes)) == ops_b,
	      "unallocated RCPC2 no PC advance / no MMIO");
}

/* ------------------------------------------------------------------------- */
/* Test 3: SIMD/FP B/H/S/D/Q single & S/D/Q pair, V31, error non-writeback   */
/* ------------------------------------------------------------------------- */

static void test_simd_and_error_non_advance(void)
{
	struct fake_bar fb = { .expected_bar = 5, .fail_after = -1 };
	struct cinder_arm64_state st;
	memset(&st, 0, sizeof(st));
	st.pc = 0x3000;

	/* Fill V0 & V1 with distinct 128-bit patterns */
	for (int i = 0; i < 16; i++) {
		st.v[0][i] = (uint8_t)(0x10 + i);
		st.v[1][i] = (uint8_t)(0x80 + i);
	}
	st.x[0] = 0xDEADBEEFDEADBEEFULL; /* canary: GP X0 must NOT be touched by SIMD! */

	/* STR Q0, [X2] (unsigned imm, V=1, size=0, opc=2) — regression for 0x3B V-bit bug! */
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 1, 2, 0, 2, 0), 5, 0x100, &st, fake_mmio, &fb), "STR Q uimm");
	CHECK(memcmp(fb.mem + 0x100, st.v[0], 16) == 0, "STR Q wrote 16 bytes");
	CHECK(st.x[0] == 0xDEADBEEFDEADBEEFULL, "GP X0 untouched");

	/* LDR Q31, [X2] (verify V31 high register index) */
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 1, 3, 0, 2, 31), 5, 0x100, &st, fake_mmio, &fb), "LDR Q31 uimm");
	CHECK(memcmp(st.v[31], st.v[0], 16) == 0, "LDR Q31 loaded 16 bytes");

	/* SIMD B (1B), H (2B), S (4B), D (8B) single — verify exact width & high-byte zeroing */
	uint8_t zeros[16] = {0};

	memset(st.v[10], 0xFF, 16);
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 1, 0, 0, 2, 1), 5, 0x110, &st, fake_mmio, &fb), "STR B");
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 1, 1, 0, 2, 10), 5, 0x110, &st, fake_mmio, &fb), "LDR B");
	CHECK(st.v[10][0] == st.v[1][0] && memcmp(st.v[10] + 1, zeros, 15) == 0, "LDR B zero-filled high 15B");

	memset(st.v[11], 0xFF, 16);
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(1, 1, 0, 0, 2, 1), 5, 0x112, &st, fake_mmio, &fb), "STR H");
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(1, 1, 1, 0, 2, 11), 5, 0x112, &st, fake_mmio, &fb), "LDR H");
	CHECK(memcmp(st.v[11], st.v[1], 2) == 0 && memcmp(st.v[11] + 2, zeros, 14) == 0, "LDR H zero-filled high 14B");

	memset(st.v[12], 0xFF, 16);
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(2, 1, 0, 0, 2, 1), 5, 0x114, &st, fake_mmio, &fb), "STR S");
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(2, 1, 1, 0, 2, 12), 5, 0x114, &st, fake_mmio, &fb), "LDR S");
	CHECK(memcmp(st.v[12], st.v[1], 4) == 0 && memcmp(st.v[12] + 4, zeros, 12) == 0, "LDR S zero-filled high 12B");

	memset(st.v[4], 0xFF, 16);
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 1, 0, 0, 2, 1), 5, 0x120, &st, fake_mmio, &fb), "STR D uimm");
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 1, 1, 0, 2, 4), 5, 0x120, &st, fake_mmio, &fb), "LDR D uimm");
	CHECK(memcmp(st.v[4], st.v[1], 8) == 0 && memcmp(st.v[4] + 8, zeros, 8) == 0, "LDR D zero-filled high 8B");

	/* Pre-index STR Q1, [X5, #16]! */
	st.x[5] = 0x7000;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(0, 1, 2, 16, 3, 5, 1), 5, 0x140, &st, fake_mmio, &fb), "STR Q pre");
	CHECK(st.x[5] == 0x7010 && memcmp(fb.mem + 0x140, st.v[1], 16) == 0, "STR Q pre wb");

	/* SIMD S pair (opc=0, 4B each) & D pair (opc=1, 8B each) + STNP/LDNP */
	st.x[5] = 0x7100;
	CHECK(cinder_bar_emulate_insn(enc_pair(0, 1, 1, 0, 2, 1, 5, 0), 5, 0x160, &st, fake_mmio, &fb), "STP S post");
	CHECK(st.x[5] == 0x7108, "STP S post wb");
	memset(st.v[13], 0xAA, 16);
	memset(st.v[14], 0xAA, 16);
	CHECK(cinder_bar_emulate_insn(enc_pair(0, 1, 3, 1, -2, 14, 5, 13), 5, 0x160, &st, fake_mmio, &fb), "LDP S pre");
	CHECK(st.x[5] == 0x7100 &&
	      memcmp(st.v[13], st.v[0], 4) == 0 && memcmp(st.v[13] + 4, zeros, 12) == 0 &&
	      memcmp(st.v[14], st.v[1], 4) == 0 && memcmp(st.v[14] + 4, zeros, 12) == 0,
	      "LDP S pre values & zero-fill");

	CHECK(cinder_bar_emulate_insn(enc_pair(1, 1, 0, 0, 0, 1, 5, 0), 5, 0x180, &st, fake_mmio, &fb), "STNP D");
	memset(st.v[15], 0xBB, 16);
	memset(st.v[16], 0xBB, 16);
	CHECK(cinder_bar_emulate_insn(enc_pair(1, 1, 0, 1, 0, 16, 5, 15), 5, 0x180, &st, fake_mmio, &fb), "LDNP D");
	CHECK(st.x[5] == 0x7100 &&
	      memcmp(st.v[15], st.v[0], 8) == 0 && memcmp(st.v[15] + 8, zeros, 8) == 0 &&
	      memcmp(st.v[16], st.v[1], 8) == 0 && memcmp(st.v[16] + 8, zeros, 8) == 0,
	      "LDNP D values & zero-fill");

	/* SIMD STP Q0, Q1, [X5], #32 + LDP Q6, Q7, [X5, #-32]! */
	st.x[5] = 0x7010;
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 1, 1, 0, 2, 1, 5, 0), 5, 0x200, &st, fake_mmio, &fb), "STP Q post");
	CHECK(st.x[5] == 0x7030, "STP Q post wb");
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 1, 3, 1, -2, 7, 5, 6), 5, 0x200, &st, fake_mmio, &fb), "LDP Q pre");
	CHECK(st.x[5] == 0x7010 && memcmp(st.v[6], st.v[0], 16) == 0 && memcmp(st.v[7], st.v[1], 16) == 0,
	      "LDP Q pre match & wb");

	/* MMIO failure mid-instruction on post-index Q load: PC, V8, AND base Rn untouched */
	fb.fail_after = (int)(atomic_load(&fb.reads) + atomic_load(&fb.writes)) + 1;
	uint64_t pc_before = st.pc;
	st.x[5] = 0x8000;
	memset(st.v[8], 0xEE, 16);
	CHECK(!cinder_bar_emulate_insn(enc_single_idx(0, 1, 3, 16, 1, 5, 8), 5, 0x100, &st, fake_mmio, &fb),
	      "partial post-index Q failure returns false");
	uint8_t expect_ee[16];
	memset(expect_ee, 0xEE, 16);
	CHECK(st.pc == pc_before && st.x[5] == 0x8000 && memcmp(st.v[8], expect_ee, 16) == 0,
	      "PC, Rn, and V8 untouched on post-index Q MMIO failure");

	/* Failure non-writeback on pre-index GP load */
	fb.fail_after = (int)(atomic_load(&fb.reads) + atomic_load(&fb.writes));
	st.x[20] = 0x4242424242424242ULL;
	st.x[21] = 0x9999;
	CHECK(!cinder_bar_emulate_insn(enc_single_idx(3, 0, 1, -8, 3, 21, 20), 5, 0x100, &st, fake_mmio, &fb),
	      "pre-index GP failure returns false");
	CHECK(st.pc == pc_before && st.x[20] == 0x4242424242424242ULL && st.x[21] == 0x9999,
	      "PC, Rt, and Rn untouched on pre-index GP failure");

	/* Partial GP LDP failure (2nd half fails -> neither Rt, Rt2, nor base Rn mutated!) */
	fb.fail_after = (int)(atomic_load(&fb.reads) + atomic_load(&fb.writes)) + 1;
	st.x[22] = 0x1111111111111111ULL;
	st.x[23] = 0x2222222222222222ULL;
	st.x[24] = 0xA000;
	CHECK(!cinder_bar_emulate_insn(enc_pair(2, 0, 3, 1, 2, 23, 24, 22), 5, 0x200, &st, fake_mmio, &fb),
	      "partial GP LDP failure returns false");
	CHECK(st.pc == pc_before && st.x[22] == 0x1111111111111111ULL &&
	      st.x[23] == 0x2222222222222222ULL && st.x[24] == 0xA000,
	      "partial GP LDP leaves Rt, Rt2, Rn, and PC untouched");

	/* Partial SIMD LDP Q failure (2nd reg fails -> neither V17, V18, nor base Rn mutated!) */
	fb.fail_after = (int)(atomic_load(&fb.reads) + atomic_load(&fb.writes)) + 2;
	memset(st.v[17], 0xCC, 16);
	memset(st.v[18], 0xDD, 16);
	st.x[25] = 0xB000;
	CHECK(!cinder_bar_emulate_insn(enc_pair(2, 1, 1, 1, 2, 18, 25, 17), 5, 0x200, &st, fake_mmio, &fb),
	      "partial SIMD LDP Q failure returns false");
	uint8_t expect_cc[16], expect_dd[16];
	memset(expect_cc, 0xCC, 16);
	memset(expect_dd, 0xDD, 16);
	CHECK(st.pc == pc_before && st.x[25] == 0xB000 &&
	      memcmp(st.v[17], expect_cc, 16) == 0 && memcmp(st.v[18], expect_dd, 16) == 0,
	      "partial SIMD LDP Q leaves V17, V18, Rn, and PC untouched");
}

/* ------------------------------------------------------------------------- */
/* Test 4: Bounded extent checks & offset wraparound protection              */
/* ------------------------------------------------------------------------- */

static void test_bounded_extents(void)
{
	struct fake_bar fb = { .expected_bar = 0, .fail_after = -1 };
	for (unsigned i = 0; i < 64u; i++)
		fb.mem[i] = (uint8_t)(0xA0u + i);

	struct cinder_arm64_state st;
	memset(&st, 0, sizeof(st));
	st.pc = 0x4000;
	st.x[2] = 0x5000;
	memset(st.v[3], 0x77, 16);
	memset(st.v[4], 0x88, 16);

	uint64_t ops_before = atomic_load(&fb.reads) + atomic_load(&fb.writes);

	/* 16B Q load with max_bytes = 8 must be rejected with zero MMIO calls */
	CHECK(!cinder_bar_emulate_insn_bounded(enc_single_uimm(0, 1, 3, 0, 2, 3), 0, 0, 8u, &st, fake_mmio, &fb),
	      "16B LDR Q rejected when max_bytes=8");
	CHECK(!cinder_bar_emulate_insn_bounded(enc_single_uimm(0, 1, 2, 0, 2, 3), 0, 0, 15u, &st, fake_mmio, &fb),
	      "16B STR Q rejected when max_bytes=15");

	/* 32B Q pair load/store with max_bytes = 16 or 31 must be rejected with zero MMIO calls */
	CHECK(!cinder_bar_emulate_insn_bounded(enc_pair(2, 1, 1, 1, 2, 4, 2, 3), 0, 0, 16u, &st, fake_mmio, &fb),
	      "32B LDP Q rejected when max_bytes=16");
	CHECK(!cinder_bar_emulate_insn_bounded(enc_pair(2, 1, 1, 0, 2, 4, 2, 3), 0, 0, 31u, &st, fake_mmio, &fb),
	      "32B STP Q rejected when max_bytes=31");

	/* GP pair (16B), GP single (8B), LDAR (8B), LDAPUR (8B) bounded rejections */
	CHECK(!cinder_bar_emulate_insn_bounded(enc_pair(2, 0, 2, 1, 0, 6, 2, 5), 0, 0, 8u, &st, fake_mmio, &fb),
	      "16B LDP X rejected when max_bytes=8");
	CHECK(!cinder_bar_emulate_insn_bounded(enc_single_uimm(3, 0, 1, 0, 2, 5), 0, 0, 4u, &st, fake_mmio, &fb),
	      "8B LDR X rejected when max_bytes=4");
	CHECK(!cinder_bar_emulate_insn_bounded(enc_ldar_stlr(3, 1, 2, 5), 0, 0, 4u, &st, fake_mmio, &fb),
	      "8B LDAR X rejected when max_bytes=4");
	CHECK(!cinder_bar_emulate_insn_bounded(enc_rcpc2(3, 1, 0, 2, 5), 0, 0, 4u, &st, fake_mmio, &fb),
	      "8B LDAPUR X rejected when max_bytes=4");

	/* Offset wraparound rejected even when max_bytes == 0 (unbounded) */
	CHECK(!cinder_bar_emulate_insn_bounded(enc_single_uimm(3, 0, 1, 0, 2, 5), 0, UINT64_MAX - 4u, 0u, &st, fake_mmio, &fb),
	      "8B LDR X offset wraparound rejected");
	CHECK(!cinder_bar_emulate_insn_bounded(enc_single_uimm(0, 1, 3, 0, 2, 3), 0, UINT64_MAX - 15u, 0u, &st, fake_mmio, &fb),
	      "16B LDR Q offset wraparound rejected");
	CHECK(!cinder_bar_emulate_insn_bounded(enc_pair(2, 1, 2, 1, 0, 4, 2, 3), 0, UINT64_MAX - 31u, 0u, &st, fake_mmio, &fb),
	      "32B LDP Q offset wraparound rejected");

	uint8_t expect_77[16], expect_88[16];
	memset(expect_77, 0x77, 16);
	memset(expect_88, 0x88, 16);
	CHECK(st.pc == 0x4000 && st.x[2] == 0x5000 &&
	      memcmp(st.v[3], expect_77, 16) == 0 && memcmp(st.v[4], expect_88, 16) == 0 &&
	      (atomic_load(&fb.reads) + atomic_load(&fb.writes)) == ops_before,
	      "rejected bounded/wraparound insns performed 0 MMIO ops and left state untouched");

	/* Exact-fit bounds succeed */
	CHECK(cinder_bar_emulate_insn_bounded(enc_single_uimm(0, 1, 3, 0, 2, 3), 0, 0, 16u, &st, fake_mmio, &fb),
	      "16B LDR Q succeeds at exact max_bytes=16");
	CHECK(memcmp(st.v[3], fb.mem, 16) == 0 && st.pc == 0x4004, "16B LDR Q exact-fit data");

	CHECK(cinder_bar_emulate_insn_bounded(enc_pair(2, 1, 2, 1, 0, 4, 2, 3), 0, 16u, 32u, &st, fake_mmio, &fb),
	      "32B LDP Q succeeds at exact max_bytes=32");
	CHECK(memcmp(st.v[3], fb.mem + 16u, 16) == 0 && memcmp(st.v[4], fb.mem + 32u, 16) == 0 && st.pc == 0x4008,
	      "32B LDP Q exact-fit data");

	/* Negative decoder tests: LDTR/STTR, MTE (STG/STZG/LDG), and STGP must be rejected with 0 MMIO ops */
	static const uint32_t rejected_insns[] = {
		0xF8000841u, /* sttr x1, [x2] */
		0xF8400841u, /* ldtr x1, [x2] */
		0xB8408841u, /* ldtr w1, [x2, #8] */
		0x38400841u, /* ldtrb w1, [x2] */
		0xB8800841u, /* ldtrsw x1, [x2] */
		0xD9200841u, /* stg x1, [x2] */
		0xD9201C41u, /* stg x1, [x2, #16]! */
		0xD9201441u, /* stg x1, [x2], #16 */
		0xD9600841u, /* stzg x1, [x2] */
		0xD9600041u, /* ldg x1, [x2] */
		0x69000861u, /* stgp x1, x2, [x3] */
		0x69808861u, /* stgp x1, x2, [x3, #16]! */
		0x68808861u, /* stgp x1, x2, [x3], #16 */
	};
	uint64_t pc_neg = st.pc;
	uint64_t ops_neg = atomic_load(&fb.reads) + atomic_load(&fb.writes);
	struct cinder_arm64_state snap_neg = st;
	for (size_t i = 0; i < sizeof(rejected_insns) / sizeof(rejected_insns[0]); i++) {
		CHECK(!cinder_bar_emulate_insn_bounded(rejected_insns[i], 0, 0, 64u, &st, fake_mmio, &fb),
		      "unsupported insn 0x%08x rejected", rejected_insns[i]);
	}
	CHECK(st.pc == pc_neg && memcmp(&st, &snap_neg, sizeof(st)) == 0 &&
	      (atomic_load(&fb.reads) + atomic_load(&fb.writes)) == ops_neg,
	      "LDTR/STTR, MTE, and STGP left state untouched with 0 MMIO calls");

	/* ucontext validation: NULL ucontext, NULL uc_mcontext, zero PC, unaligned PC */
	CHECK(!cinder_bar_handle_ucontext_bounded(NULL, 0, 0, 16u, fake_mmio, &fb),
	      "NULL ucontext rejected");

	ucontext_t uc;
	memset(&uc, 0, sizeof(uc));
	uc.uc_mcontext = NULL;
	CHECK(!cinder_bar_handle_ucontext_bounded(&uc, 0, 0, 16u, fake_mmio, &fb),
	      "ucontext with NULL uc_mcontext rejected");

#if defined(__aarch64__)
	uint32_t insn_buf[2] = {
		enc_single_uimm(2, 0, 1, 0, 2, 1), /* ldr w1, [x2] */
		0u,
	};
	struct __darwin_mcontext64 mc;
	memset(&mc, 0, sizeof(mc));
	uc.uc_mcontext = &mc;

	uint64_t ops_uc = atomic_load(&fb.reads) + atomic_load(&fb.writes);
	mc.__ss.__pc = 0u;
	CHECK(!cinder_bar_handle_ucontext_bounded(&uc, 0, 0, 16u, fake_mmio, &fb),
	      "ucontext with pc == 0 rejected");

	for (uintptr_t misalign = 1u; misalign <= 3u; misalign++) {
		mc.__ss.__pc = (uint64_t)((uintptr_t)insn_buf + misalign);
		CHECK(!cinder_bar_handle_ucontext_bounded(&uc, 0, 0, 16u, fake_mmio, &fb),
		      "ucontext with unaligned pc (+%lu) rejected", (unsigned long)misalign);
	}
	CHECK((atomic_load(&fb.reads) + atomic_load(&fb.writes)) == ops_uc,
	      "rejected ucontext checks performed 0 MMIO calls");

	/* Valid aligned synthetic ucontext succeeds (zeroed __es allowed for direct helper) */
	mc.__ss.__pc = (uint64_t)(uintptr_t)&insn_buf[0];
	mc.__ss.__x[1] = ~0ULL;
	CHECK(cinder_bar_handle_ucontext_bounded(&uc, 0, 0, 16u, fake_mmio, &fb),
	      "valid synthetic ucontext succeeds");
	uint32_t expected_w1 = 0;
	memcpy(&expected_w1, fb.mem, sizeof(expected_w1));
	CHECK(mc.__ss.__x[1] == (uint64_t)expected_w1 &&
	      mc.__ss.__pc == (uint64_t)(uintptr_t)&insn_buf[0] + 4u,
	      "synthetic ucontext updated Rt and advanced PC");
#endif
}

/* ------------------------------------------------------------------------- */
/* Test 5-7: Live macOS arm64 PROT_NONE trapping, unregister_ctx & MT stress */
/* ------------------------------------------------------------------------- */

#if defined(__aarch64__)
static _Thread_local sigjmp_buf              tls_chain_jmp;
static _Thread_local volatile sig_atomic_t   tls_catch_segv = 0;
static _Thread_local volatile sig_atomic_t   tls_chain_called = 0;

static void prior_segv_handler(int sig, siginfo_t *si, void *uap)
{
	(void)sig;
	(void)si;
	(void)uap;
	if (tls_catch_segv) {
		tls_chain_called = 1;
		siglongjmp(tls_chain_jmp, 1);
	}
	signal(sig, SIG_DFL);
	raise(sig);
}

__attribute__((noinline))
static void do_memcpy_trapped(void *dst, const void *src, size_t n)
{
	memcpy(dst, src, n);
}

static bool probe_read_chains_to_prior(void *addr)
{
	tls_chain_called = 0;
	if (sigsetjmp(tls_chain_jmp, 1) == 0) {
		tls_catch_segv = 1;
		atomic_signal_fence(memory_order_seq_cst);
		volatile uint32_t *p = (volatile uint32_t *)addr;
		(void)*p;
		atomic_signal_fence(memory_order_seq_cst);
		tls_catch_segv = 0;
	} else {
		tls_catch_segv = 0;
	}
	return tls_chain_called == 1;
}

static void test_live_prot_none_trap_and_chaining(void)
{
	void *page = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(page != MAP_FAILED, "mmap PROT_NONE");

	struct fake_bar fb = { .expected_bar = 5, .fail_after = -1 };
	CHECK(cinder_bar_trap_register((uintptr_t)page, 4096u, 77u, 5u, 0u, fake_mmio, &fb),
	      "register BAR region");

	/* 1. Volatile scalar 8/16/32/64-bit stores & loads */
	volatile uint8_t  *p8  = (volatile uint8_t  *)((uint8_t *)page + 0x10);
	volatile uint16_t *p16 = (volatile uint16_t *)((uint8_t *)page + 0x12);
	volatile uint32_t *p32 = (volatile uint32_t *)((uint8_t *)page + 0x14);
	volatile uint64_t *p64 = (volatile uint64_t *)((uint8_t *)page + 0x18);
	*p8  = 0xF5u;
	*p16 = 0xBEEFu;
	*p32 = 0xCAFEBABEu;
	*p64 = 0x0123456789ABCDEULL;
	CHECK(*p8 == 0xF5u && *p16 == 0xBEEFu && *p32 == 0xCAFEBABEu && *p64 == 0x0123456789ABCDEULL,
	      "volatile scalar R/W trapped");

	/* 2. Real signed loads (LDRSB / LDRSH / LDRSW) */
	volatile int8_t  *s8  = (volatile int8_t  *)((uint8_t *)page + 0x10);
	volatile int16_t *s16 = (volatile int16_t *)((uint8_t *)page + 0x12);
	volatile int32_t *s32 = (volatile int32_t *)((uint8_t *)page + 0x14);
	CHECK((int64_t)*s8 == -11 && (int64_t)*s16 == -16657 && (int64_t)*s32 == (int32_t)0xCAFEBABEu,
	      "signed volatile loads trapped");

	/* 3. C11 atomic release store + acquire load (STLR + LDAR/LDAPR) */
	_Atomic uint64_t *a64 = (_Atomic uint64_t *)((uint8_t *)page + 0x40);
	atomic_store_explicit(a64, 0xFACEFEED12340000ULL, memory_order_release);
	uint64_t av = atomic_load_explicit(a64, memory_order_acquire);
	CHECK(av == 0xFACEFEED12340000ULL, "atomic STLR/LDAR(PR) trapped");

	/* 4. 256-byte memcpy (exercises NEON LDR/STR/LDP/STP Q) */
	uint8_t src_buf[256], dst_buf[256];
	for (size_t i = 0; i < sizeof(src_buf); i++)
		src_buf[i] = (uint8_t)(i * 7u + 3u);
	do_memcpy_trapped((uint8_t *)page + 0x100, src_buf, sizeof(src_buf));
	memset(dst_buf, 0, sizeof(dst_buf));
	do_memcpy_trapped(dst_buf, (uint8_t *)page + 0x100, sizeof(dst_buf));
	CHECK(memcmp(src_buf, dst_buf, sizeof(src_buf)) == 0, "256B NEON memcpy round-trip");
	CHECK(memcmp(fb.mem + 0x100, src_buf, sizeof(src_buf)) == 0, "fake BAR received exact bytes");

	/* 5. Unregister returning min_va and summed length across 2 extents */
	CHECK(cinder_bar_trap_register((uintptr_t)page + 4096u, 4096u, 77u, 5u, 4096u, fake_mmio, &fb),
	      "register 2nd extent");
	uintptr_t unreg_va = 0;
	uint64_t unreg_bytes = 0;
	cinder_bar_trap_unregister(77u, &fb, &unreg_va, &unreg_bytes);
	CHECK(unreg_va == (uintptr_t)page && unreg_bytes == 8192u,
	      "unregister returned min_va & summed bytes");

	/* 6. Verify signal chaining to prior_segv_handler on an unregistered PROT_NONE page */
	CHECK(probe_read_chains_to_prior((uint8_t *)page + 8192u),
	      "unregistered fault chained cleanly to prior SIGSEGV handler");

	munmap(page, 16384u);
}

static void test_live_unregister_ctx(void)
{
	void *page_a = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	void *page_b = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(page_a != MAP_FAILED && page_b != MAP_FAILED, "mmap unregister_ctx pages");

	struct fake_bar fb_a = { .expected_bar = 0, .fail_after = -1 };
	struct fake_bar fb_b = { .expected_bar = 2, .fail_after = -1 };

	CHECK(cinder_bar_trap_register((uintptr_t)page_a, 4096u, 301u, 0u, 0u, fake_mmio, &fb_a), "reg a1");
	CHECK(cinder_bar_trap_register((uintptr_t)page_a + 4096u, 4096u, 302u, 0u, 0x100u, fake_mmio, &fb_a), "reg a2");
	CHECK(cinder_bar_trap_register((uintptr_t)page_b, 4096u, 303u, 2u, 0u, fake_mmio, &fb_b), "reg b1");

	volatile uint32_t *pa1 = (volatile uint32_t *)((uint8_t *)page_a + 0x20);
	volatile uint32_t *pa2 = (volatile uint32_t *)((uint8_t *)page_a + 4096u + 0x20);
	volatile uint32_t *pb  = (volatile uint32_t *)((uint8_t *)page_b + 0x20);

	*pa1 = 0x11112222u;
	*pa2 = 0x33334444u;
	*pb  = 0x55556666u;
	CHECK(*pa1 == 0x11112222u && *pa2 == 0x33334444u && *pb == 0x55556666u,
	      "all ctx regions trapped before unregister_ctx");

	/* Unregister all regions for fb_a only */
	cinder_bar_trap_unregister_ctx(&fb_a);

	/* fb_b must still trap cleanly */
	*pb = 0x77778888u;
	CHECK(*pb == 0x77778888u, "fb_b unaffected by unregister_ctx(&fb_a)");

	/* Both extents of fb_a must now chain to prior handler */
	CHECK(probe_read_chains_to_prior((void *)pa1), "fb_a extent 1 unregistered");
	CHECK(probe_read_chains_to_prior((void *)pa2), "fb_a extent 2 unregistered");

	/* Now unregister fb_b as well */
	cinder_bar_trap_unregister_ctx(&fb_b);
	CHECK(probe_read_chains_to_prior((void *)pb), "fb_b unregistered");

	munmap(page_a, 16384u);
	munmap(page_b, 16384u);
}

/* Multi-threaded stress: concurrent register/unregister + live PROT_NONE faults + UAF drain */

#define UAF_MAGIC_LIVE  0x55AA1234u
#define UAF_MAGIC_FREED 0xDEAD0000u

struct uaf_ctx {
	_Atomic uint32_t magic;
	_Atomic uint64_t hits;
};

static _Atomic bool     g_stress_stop = false;
static _Atomic uint64_t g_uaf_corruptions = 0;
static _Atomic uint64_t g_uaf_trapped = 0;
static _Atomic uint64_t g_uaf_chained = 0;
static _Atomic uint64_t g_steady_errors = 0;

static int uaf_mmio(void *ctx, uint32_t bar, uint64_t offset,
		    uint32_t width, bool is_write, uint64_t *val)
{
	(void)bar;
	(void)offset;
	(void)width;
	struct uaf_ctx *uc = (struct uaf_ctx *)ctx;
	if (!uc || !val)
		return -1;
	if (atomic_load_explicit(&uc->magic, memory_order_acquire) != UAF_MAGIC_LIVE)
		atomic_fetch_add_explicit(&g_uaf_corruptions, 1u, memory_order_relaxed);

	atomic_fetch_add_explicit(&uc->hits, 1u, memory_order_relaxed);

	/* Widen in-flight handler window to stress drain_active_faults() */
	volatile unsigned spin = 0;
	for (unsigned i = 0; i < 128u; i++)
		spin += i;
	(void)spin;

	if (atomic_load_explicit(&uc->magic, memory_order_acquire) != UAF_MAGIC_LIVE)
		atomic_fetch_add_explicit(&g_uaf_corruptions, 1u, memory_order_relaxed);

	if (!is_write)
		*val = 0x13579BDF2468ACE0ULL;
	return 0;
}

struct steady_worker_arg {
	uint8_t *page;
	size_t   slice_offset;
	uint32_t seed;
};

static void *steady_fault_worker(void *arg)
{
	struct steady_worker_arg *w = (struct steady_worker_arg *)arg;
	uint8_t src[64], dst[64];

	for (unsigned iter = 0; iter < 150u && !atomic_load_explicit(&g_stress_stop, memory_order_acquire); iter++) {
		volatile uint64_t *p64 = (volatile uint64_t *)(w->page + w->slice_offset);
		uint64_t expect = ((uint64_t)w->seed << 32) | iter;
		*p64 = expect;
		if (*p64 != expect)
			atomic_fetch_add_explicit(&g_steady_errors, 1u, memory_order_relaxed);

		for (size_t i = 0; i < sizeof(src); i++)
			src[i] = (uint8_t)(w->seed + iter + i);
		do_memcpy_trapped(w->page + w->slice_offset + 64u, src, sizeof(src));
		memset(dst, 0, sizeof(dst));
		do_memcpy_trapped(dst, w->page + w->slice_offset + 64u, sizeof(dst));
		if (memcmp(src, dst, sizeof(src)) != 0)
			atomic_fetch_add_explicit(&g_steady_errors, 1u, memory_order_relaxed);
	}
	return NULL;
}

static void *uaf_fault_worker(void *arg)
{
	uint8_t *page_uaf = (uint8_t *)arg;
	while (!atomic_load_explicit(&g_stress_stop, memory_order_acquire)) {
		if (sigsetjmp(tls_chain_jmp, 1) == 0) {
			tls_catch_segv = 1;
			atomic_signal_fence(memory_order_seq_cst);
			volatile uint64_t *p = (volatile uint64_t *)(page_uaf + 0x40);
			uint64_t v = *p;
			atomic_signal_fence(memory_order_seq_cst);
			tls_catch_segv = 0;
			if (v != 0x13579BDF2468ACE0ULL)
				atomic_fetch_add_explicit(&g_uaf_corruptions, 1u, memory_order_relaxed);
			atomic_fetch_add_explicit(&g_uaf_trapped, 1u, memory_order_relaxed);
		} else {
			tls_catch_segv = 0;
			atomic_fetch_add_explicit(&g_uaf_chained, 1u, memory_order_relaxed);
		}
	}
	return NULL;
}

static void *slot_churn_worker(void *arg)
{
	uint8_t *page_churn = (uint8_t *)arg;
	struct fake_bar dummy_fb = { .expected_bar = 0, .fail_after = -1 };
	uint64_t iter = 0;

	while (!atomic_load_explicit(&g_stress_stop, memory_order_acquire)) {
		uint64_t h = 400u + (iter & 7u);
		uintptr_t va = (uintptr_t)(page_churn + (iter & 7u) * 512u);
		if (cinder_bar_trap_register(va, 512u, h, 0u, 0u, fake_mmio, &dummy_fb)) {
			if (iter & 1u)
				cinder_bar_trap_unregister(h, &dummy_fb, NULL, NULL);
			else
				cinder_bar_trap_unregister_ctx(&dummy_fb);
		}
		iter++;
	}
	cinder_bar_trap_unregister_ctx(&dummy_fb);
	return NULL;
}

static void test_live_multithread_stress(void)
{
	void *page_steady = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	void *page_uaf    = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	void *page_churn  = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(page_steady != MAP_FAILED && page_uaf != MAP_FAILED && page_churn != MAP_FAILED,
	      "mmap stress pages");

	struct fake_bar fb_steady = { .expected_bar = 5, .fail_after = -1 };
	CHECK(cinder_bar_trap_register((uintptr_t)page_steady, 4096u, 500u, 5u, 0u, fake_mmio, &fb_steady),
	      "register steady stress page");

	atomic_store(&g_stress_stop, false);
	atomic_store(&g_uaf_corruptions, 0u);
	atomic_store(&g_uaf_trapped, 0u);
	atomic_store(&g_uaf_chained, 0u);
	atomic_store(&g_steady_errors, 0u);

	struct steady_worker_arg w0 = { .page = (uint8_t *)page_steady, .slice_offset = 0u,    .seed = 0x11u };
	struct steady_worker_arg w1 = { .page = (uint8_t *)page_steady, .slice_offset = 1024u, .seed = 0x77u };

	pthread_t th_s0, th_s1, th_uaf, th_churn;
	CHECK(pthread_create(&th_s0, NULL, steady_fault_worker, &w0) == 0, "spawn steady 0");
	CHECK(pthread_create(&th_s1, NULL, steady_fault_worker, &w1) == 0, "spawn steady 1");
	CHECK(pthread_create(&th_uaf, NULL, uaf_fault_worker, page_uaf) == 0, "spawn uaf worker");
	CHECK(pthread_create(&th_churn, NULL, slot_churn_worker, page_churn) == 0, "spawn churn worker");

	/* Main thread rapidly registers, lets uaf_fault_worker trap, unregisters & immediately poisons+frees ctx */
	for (unsigned round = 0; round < 80u; round++) {
		struct uaf_ctx *ctx = (struct uaf_ctx *)calloc(1u, sizeof(*ctx));
		CHECK(ctx != NULL, "calloc uaf_ctx");
		atomic_store_explicit(&ctx->magic, UAF_MAGIC_LIVE, memory_order_release);

		CHECK(cinder_bar_trap_register((uintptr_t)page_uaf, 4096u, 600u + round, 2u, 0u, uaf_mmio, ctx),
		      "register uaf page");

		/* Wait briefly for at least a few hits (bounded spin so test stays fast) */
		for (unsigned wait = 0; wait < 200u; wait++) {
			if (atomic_load_explicit(&ctx->hits, memory_order_relaxed) >= 2u)
				break;
			sched_yield();
		}

		if (round & 1u)
			cinder_bar_trap_unregister(600u + round, ctx, NULL, NULL);
		else
			cinder_bar_trap_unregister_ctx(ctx);

		/* Poison & free immediately after unregister returns; drain_active_faults must protect in-flight handlers */
		atomic_store_explicit(&ctx->magic, UAF_MAGIC_FREED, memory_order_release);
		free(ctx);
	}

	/* Wait for steady workers to finish, then stop uaf + churn workers */
	pthread_join(th_s0, NULL);
	pthread_join(th_s1, NULL);
	atomic_store_explicit(&g_stress_stop, true, memory_order_release);
	pthread_join(th_uaf, NULL);
	pthread_join(th_churn, NULL);

	cinder_bar_trap_unregister(500u, &fb_steady, NULL, NULL);

	CHECK(atomic_load(&g_steady_errors) == 0u, "zero errors in concurrent steady PROT_NONE fault workers");
	CHECK(atomic_load(&g_uaf_corruptions) == 0u, "zero UAF / magic corruptions across unregister + free");
	CHECK(atomic_load(&g_uaf_trapped) > 0u, "uaf worker observed live trapped faults");

	munmap(page_steady, 16384u);
	munmap(page_uaf, 16384u);
	munmap(page_churn, 16384u);
}

static bool probe_exec_chains_to_prior(void *code_addr)
{
	tls_chain_called = 0;
	if (sigsetjmp(tls_chain_jmp, 1) == 0) {
		tls_catch_segv = 1;
		atomic_signal_fence(memory_order_seq_cst);
		void (*fn)(void) = NULL;
		uintptr_t target = (uintptr_t)code_addr;
		memcpy(&fn, &target, sizeof(fn));
		fn();
		atomic_signal_fence(memory_order_seq_cst);
		tls_catch_segv = 0;
	} else {
		tls_catch_segv = 0;
	}
	return tls_chain_called == 1;
}

static bool probe_read64_chains_to_prior(void *addr)
{
	tls_chain_called = 0;
	if (sigsetjmp(tls_chain_jmp, 1) == 0) {
		tls_catch_segv = 1;
		atomic_signal_fence(memory_order_seq_cst);
		volatile uint64_t *p = (volatile uint64_t *)addr;
		(void)*p;
		atomic_signal_fence(memory_order_seq_cst);
		tls_catch_segv = 0;
	} else {
		tls_catch_segv = 0;
	}
	return tls_chain_called == 1;
}

static bool probe_read128_chains_to_prior(void *addr)
{
	tls_chain_called = 0;
	if (sigsetjmp(tls_chain_jmp, 1) == 0) {
		tls_catch_segv = 1;
		atomic_signal_fence(memory_order_seq_cst);
		__asm__ volatile("ldr q0, [%0]" :: "r"(addr) : "v0", "memory");
		atomic_signal_fence(memory_order_seq_cst);
		tls_catch_segv = 0;
	} else {
		tls_catch_segv = 0;
	}
	return tls_chain_called == 1;
}

static void test_live_insn_abort_and_oob_chaining(void)
{
	/* 1. Live Instruction-Abort on a registered PROT_NONE BAR page must NOT emulate BAR */
	void *code_page = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(code_page != MAP_FAILED, "mmap PROT_NONE code page");

	struct fake_bar fb_exec = { .expected_bar = 0, .fail_after = -1 };
	CHECK(cinder_bar_trap_register((uintptr_t)code_page, 4096u, 701u, 0u, 0u, fake_mmio, &fb_exec),
	      "register PROT_NONE page for instruction-abort test");

	CHECK(probe_exec_chains_to_prior(code_page),
	      "live Instruction-Abort (EC=0x20 / fault==pc) chained cleanly to prior handler");
	CHECK(atomic_load(&fb_exec.reads) == 0u && atomic_load(&fb_exec.writes) == 0u,
	      "Instruction-Abort triggered 0 MMIO calls");

	cinder_bar_trap_unregister(701u, &fb_exec, NULL, NULL);
	munmap(code_page, 16384u);

	/* 2. Live bounded OOB span rejection: 4-byte BAR region in PROT_NONE page */
	void *oob_page = mmap(NULL, 16384u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(oob_page != MAP_FAILED, "mmap PROT_NONE oob page");

	struct fake_bar fb_oob = { .expected_bar = 2, .fail_after = -1 };
	CHECK(cinder_bar_trap_register((uintptr_t)oob_page, 4u, 702u, 2u, 0u, fake_mmio, &fb_oob),
	      "register 4-byte BAR region");

	/* Sanity check: 4-byte access at offset 0 succeeds */
	volatile uint32_t *p32 = (volatile uint32_t *)oob_page;
	*p32 = 0x13572468u;
	CHECK(*p32 == 0x13572468u, "in-bounds 4B access on 4B BAR region succeeded");

	uint64_t ops_before = atomic_load(&fb_oob.reads) + atomic_load(&fb_oob.writes);

	/* 8-byte LDR X at offset 0 exceeds 4-byte region -> must reject & chain */
	CHECK(probe_read64_chains_to_prior(oob_page),
	      "8-byte LDR X on 4-byte BAR region rejected and chained to prior handler");
	CHECK((atomic_load(&fb_oob.reads) + atomic_load(&fb_oob.writes)) == ops_before,
	      "OOB 8-byte LDR X performed 0 MMIO calls");

	/* 16-byte LDR Q at offset 0 exceeds 4-byte region -> must reject & chain */
	CHECK(probe_read128_chains_to_prior(oob_page),
	      "16-byte LDR Q on 4-byte BAR region rejected and chained to prior handler");
	CHECK((atomic_load(&fb_oob.reads) + atomic_load(&fb_oob.writes)) == ops_before,
	      "OOB 16-byte LDR Q performed 0 MMIO calls");

	cinder_bar_trap_unregister(702u, &fb_oob, NULL, NULL);
	munmap(oob_page, 16384u);
}

static void run_live_arm64_suites(void)
{
	/* Install prior SIGSEGV + SIGBUS handler ONCE before cinder_bar_trap_install() */
	struct sigaction sa_prior, sa_orig_segv, sa_orig_bus;
	memset(&sa_prior, 0, sizeof(sa_prior));
	sa_prior.sa_sigaction = prior_segv_handler;
	sa_prior.sa_flags     = SA_SIGINFO;
	CHECK(sigaction(SIGSEGV, &sa_prior, &sa_orig_segv) == 0, "install prior SIGSEGV");
	CHECK(sigaction(SIGBUS, &sa_prior, &sa_orig_bus) == 0, "install prior SIGBUS");

	test_live_prot_none_trap_and_chaining();
	test_live_insn_abort_and_oob_chaining();
	test_live_unregister_ctx();
	test_live_multithread_stress();

	(void)sigaction(SIGSEGV, &sa_orig_segv, NULL);
	(void)sigaction(SIGBUS, &sa_orig_bus, NULL);
}
#endif

int main(void)
{
	test_gp_single();
	test_gp_pairs_and_atomics();
	test_simd_and_error_non_advance();
	test_bounded_extents();
#if defined(__aarch64__)
	run_live_arm64_suites();
#endif

	if (g_failures == 0) {
		printf("ALL CINDER BAR FAULT TRAP OFFLINE TESTS PASSED (8/8 suites)\n");
		return 0;
	}
	fprintf(stderr, "CINDER BAR FAULT TRAP TESTS FAILED (%d failures)\n", g_failures);
	return 1;
}
