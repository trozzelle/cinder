/*
 * Offline tests for the unified ARM64 BAR Fault Trap module:
 *   1. Pure in-process ARM64 instruction decoding & emulation across all 5
 *      instruction families (unsigned/signed GP, pre/post writeback, STP/LDP/LDPSW,
 *      LDAR/STLR/LDAPR, SIMD B/H/S/D/Q single & pair, error non-advance).
 *   2. Live macOS arm64 PROT_NONE SIGSEGV trapping with real compiler-generated
 *      scalar, signed, atomic, and NEON memcpy accesses + prior-handler chaining.
 */

#include "cinder_bar_trap.h"

#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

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
	uint8_t  mem[FAKE_BAR_BYTES];
	uint32_t expected_bar;
	uint64_t reads;
	uint64_t writes;
	int      fail_after; /* >= 0: fail once (reads+writes) >= fail_after */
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
	if (fb->fail_after >= 0 && (int)(fb->reads + fb->writes) >= fb->fail_after)
		return -1;

	if (is_write) {
		memcpy(fb->mem + offset, val, width);
		fb->writes++;
	} else {
		uint64_t tmp = 0;
		memcpy(&tmp, fb->mem + offset, width);
		*val = tmp;
		fb->reads++;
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
/* Test 1: GP single-register (unsigned, signed, XZR, pre/post writeback)    */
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

	/* Post-index (+8) and pre-index (-4) writeback on Rn (including SP=31) */
	st.x[10] = 0x5000;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(3, 0, 1, 8, 1, 10, 9), 0, 0x18, &st, fake_mmio, &fb), "LDR X post");
	CHECK(st.x[9] == 0x1122334455667788ULL && st.x[10] == 0x5008, "post-index wb");

	st.sp = 0x9000;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(2, 0, 1, -4, 3, 31, 11), 0, 0x14, &st, fake_mmio, &fb), "LDR W pre SP");
	CHECK(st.x[11] == 0x80000005ULL && st.sp == 0x8FFC, "pre-index wb on SP");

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
/* Test 2: GP Pairs (STP/LDP/LDPSW) and Atomics (LDAR/STLR/LDAPR)            */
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

	/* LDPSW (signed 32-bit pair load) */
	int32_t pair32[2] = { -12345, 6789 };
	memcpy(fb.mem + 0x60, pair32, sizeof(pair32));
	CHECK(cinder_bar_emulate_insn(enc_pair(1, 0, 2, 1, 0, 7, 3, 6), 2, 0x60, &st, fake_mmio, &fb), "LDPSW");
	CHECK((int64_t)st.x[6] == -12345 && (int64_t)st.x[7] == 6789, "LDPSW sign-ext");

	/* STLR + LDAR + LDAPR */
	st.x[8] = 0xCAFEBABE12345678ULL;
	CHECK(cinder_bar_emulate_insn(enc_ldar_stlr(3, 0, 3, 8), 2, 0x80, &st, fake_mmio, &fb), "STLR X");
	CHECK(cinder_bar_emulate_insn(enc_ldar_stlr(3, 1, 3, 9), 2, 0x80, &st, fake_mmio, &fb), "LDAR X");
	CHECK(st.x[9] == st.x[8], "LDAR X match");
	CHECK(cinder_bar_emulate_insn(enc_ldapr(2, 3, 10), 2, 0x80, &st, fake_mmio, &fb), "LDAPR W");
	CHECK(st.x[10] == 0x12345678ULL, "LDAPR W match");
}

/* ------------------------------------------------------------------------- */
/* Test 3: SIMD/FP single (B/H/S/D/Q) & pair (S/D/Q) + V-bit regression      */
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

	/* LDR Q3, [X2] (unsigned imm, V=1, size=0, opc=3) */
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(0, 1, 3, 0, 2, 3), 5, 0x100, &st, fake_mmio, &fb), "LDR Q uimm");
	CHECK(memcmp(st.v[3], st.v[0], 16) == 0, "LDR Q loaded 16 bytes");

	/* STR D1 + LDR D4 (size=3, V=1, opc=0/1) — verify upper 8 bytes of V4 are zeroed */
	memset(st.v[4], 0xFF, 16);
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 1, 0, 0, 2, 1), 5, 0x120, &st, fake_mmio, &fb), "STR D uimm");
	CHECK(cinder_bar_emulate_insn(enc_single_uimm(3, 1, 1, 0, 2, 4), 5, 0x120, &st, fake_mmio, &fb), "LDR D uimm");
	uint8_t zeros[8] = {0};
	CHECK(memcmp(st.v[4], st.v[1], 8) == 0 && memcmp(st.v[4] + 8, zeros, 8) == 0, "LDR D zero-filled high 64b");

	/* Pre-index STR Q1, [X5, #16]! */
	st.x[5] = 0x7000;
	CHECK(cinder_bar_emulate_insn(enc_single_idx(0, 1, 2, 16, 3, 5, 1), 5, 0x140, &st, fake_mmio, &fb), "STR Q pre");
	CHECK(st.x[5] == 0x7010 && memcmp(fb.mem + 0x140, st.v[1], 16) == 0, "STR Q pre wb");

	/* SIMD STP Q0, Q1, [X5], #32 + LDP Q6, Q7, [X5, #-32]! */
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 1, 1, 0, 2, 1, 5, 0), 5, 0x200, &st, fake_mmio, &fb), "STP Q post");
	CHECK(st.x[5] == 0x7030, "STP Q post wb");
	CHECK(cinder_bar_emulate_insn(enc_pair(2, 1, 3, 1, -2, 7, 5, 6), 5, 0x200, &st, fake_mmio, &fb), "LDP Q pre");
	CHECK(st.x[5] == 0x7010 && memcmp(st.v[6], st.v[0], 16) == 0 && memcmp(st.v[7], st.v[1], 16) == 0,
	      "LDP Q pre match & wb");

	/* MMIO failure mid-instruction must NOT advance PC or corrupt destination register */
	fb.fail_after = (int)(fb.reads + fb.writes) + 1; /* fail on 2nd 8-byte half of Q load */
	uint64_t pc_before = st.pc;
	memset(st.v[8], 0xEE, 16);
	CHECK(!cinder_bar_emulate_insn(enc_single_uimm(0, 1, 3, 0, 2, 8), 5, 0x100, &st, fake_mmio, &fb),
	      "partial Q failure returns false");
	uint8_t expect_ee[16];
	memset(expect_ee, 0xEE, 16);
	CHECK(st.pc == pc_before && memcmp(st.v[8], expect_ee, 16) == 0,
	      "PC and V8 untouched on MMIO failure");
}

/* ------------------------------------------------------------------------- */
/* Test 4: Live macOS arm64 PROT_NONE SIGSEGV trapping & handler chaining    */
/* ------------------------------------------------------------------------- */

#if defined(__aarch64__)
static sigjmp_buf g_chain_jmp;
static volatile sig_atomic_t g_chain_called = 0;

static void prior_segv_handler(int sig, siginfo_t *si, void *uap)
{
	(void)sig;
	(void)si;
	(void)uap;
	g_chain_called = 1;
	siglongjmp(g_chain_jmp, 1);
}

__attribute__((noinline))
static void do_memcpy_trapped(void *dst, const void *src, size_t n)
{
	memcpy(dst, src, n);
}

static void test_live_prot_none_trap_and_chaining(void)
{
	/* Install a prior SIGSEGV + SIGBUS handler BEFORE cinder_bar_trap_register() */
	struct sigaction sa_prior, sa_orig_segv, sa_orig_bus;
	memset(&sa_prior, 0, sizeof(sa_prior));
	sa_prior.sa_sigaction = prior_segv_handler;
	sa_prior.sa_flags     = SA_SIGINFO;
	CHECK(sigaction(SIGSEGV, &sa_prior, &sa_orig_segv) == 0, "install prior SIGSEGV");
	CHECK(sigaction(SIGBUS, &sa_prior, &sa_orig_bus) == 0, "install prior SIGBUS");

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
	g_chain_called = 0;
	if (sigsetjmp(g_chain_jmp, 1) == 0) {
		volatile uint32_t *unreg = (volatile uint32_t *)((uint8_t *)page + 8192u);
		(void)*unreg;
	}
	CHECK(g_chain_called == 1, "unregistered fault chained cleanly to prior SIGSEGV handler");

	munmap(page, 16384u);
	(void)sigaction(SIGSEGV, &sa_orig_segv, NULL);
	(void)sigaction(SIGBUS, &sa_orig_bus, NULL);
}
#endif

int main(void)
{
	test_gp_single();
	test_gp_pairs_and_atomics();
	test_simd_and_error_non_advance();
#if defined(__aarch64__)
	test_live_prot_none_trap_and_chaining();
#endif

	if (g_failures == 0) {
		printf("ALL CINDER BAR FAULT TRAP OFFLINE TESTS PASSED (4/4 suites)\n");
		return 0;
	}
	fprintf(stderr, "CINDER BAR FAULT TRAP TESTS FAILED (%d failures)\n", g_failures);
	return 1;
}
