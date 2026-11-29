/*
 * Cinder: cinder_bar_trap.c
 *
 * Plain-C11 implementation of the unified ARM64 BAR Fault Trap module.
 */

#include "cinder_bar_trap.h"

#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/ucontext.h>

/* ------------------------------------------------------------------------- */
/* Pure in-process ARM64 load/store decoder & emulator                       */
/* ------------------------------------------------------------------------- */

static uint64_t get_xreg(const struct cinder_arm64_state *st, unsigned int r, bool is_base)
{
	if (r < 29u)
		return st->x[r];
	if (r == 29u)
		return st->fp;
	if (r == 30u)
		return st->lr;
	return is_base ? st->sp : 0ULL;
}

static void set_xreg(struct cinder_arm64_state *st, unsigned int r, uint64_t val, bool is_base)
{
	if (r < 29u)
		st->x[r] = val;
	else if (r == 29u)
		st->fp = val;
	else if (r == 30u)
		st->lr = val;
	else if (is_base)
		st->sp = val;
}

static uint64_t apply_sign_ext(uint64_t val, uint32_t width, bool sign_ext, unsigned int dst_bits)
{
	if (sign_ext) {
		if (width == 1u)
			val = (uint64_t)(int64_t)(int8_t)val;
		else if (width == 2u)
			val = (uint64_t)(int64_t)(int16_t)val;
		else if (width == 4u)
			val = (uint64_t)(int64_t)(int32_t)val;
		if (dst_bits == 32u)
			val &= 0xFFFFFFFFULL;
	} else if (width < 8u) {
		val &= (1ULL << (width * 8u)) - 1ULL;
	}
	return val;
}

static int mmio_read_vreg(cinder_bar_mmio_fn mmio_rw, void *mmio_ctx,
			  uint32_t bar, uint64_t offset, uint32_t width, uint8_t dst[16])
{
	memset(dst, 0, 16);
	if (width == 16u) {
		uint64_t lo = 0, hi = 0;
		if (mmio_rw(mmio_ctx, bar, offset, 8u, false, &lo) != 0)
			return -1;
		if (mmio_rw(mmio_ctx, bar, offset + 8u, 8u, false, &hi) != 0)
			return -1;
		memcpy(dst, &lo, 8);
		memcpy(dst + 8, &hi, 8);
		return 0;
	}
	uint64_t v = 0;
	if (mmio_rw(mmio_ctx, bar, offset, width, false, &v) != 0)
		return -1;
	memcpy(dst, &v, width);
	return 0;
}

static int mmio_write_vreg(cinder_bar_mmio_fn mmio_rw, void *mmio_ctx,
			   uint32_t bar, uint64_t offset, uint32_t width, const uint8_t src[16])
{
	if (width == 16u) {
		uint64_t lo = 0, hi = 0;
		memcpy(&lo, src, 8);
		memcpy(&hi, src + 8, 8);
		if (mmio_rw(mmio_ctx, bar, offset, 8u, true, &lo) != 0)
			return -1;
		if (mmio_rw(mmio_ctx, bar, offset + 8u, 8u, true, &hi) != 0)
			return -1;
		return 0;
	}
	uint64_t v = 0;
	memcpy(&v, src, width);
	return mmio_rw(mmio_ctx, bar, offset, width, true, &v);
}

bool cinder_bar_emulate_insn(uint32_t insn, uint32_t bar, uint64_t offset,
			     struct cinder_arm64_state *state,
			     cinder_bar_mmio_fn mmio_rw, void *mmio_ctx)
{
	if (!state || !mmio_rw)
		return false;

	/*
	 * 1. Load-Acquire / Store-Release:
	 *    - LDAR / STLR / LDARB / STLRB / LDARH / STLRH (ARMv8.0)
	 *    - LDAPR / LDAPRB / LDAPRH (ARMv8.3 RCpc)
	 */
	if ((insn & 0x3FBFFC00u) == 0x089FFC00u) {
		unsigned int size  = (insn >> 30) & 3u;
		bool is_load       = ((insn >> 22) & 1u) != 0;
		unsigned int rt    = insn & 31u;
		uint32_t width     = 1u << size;
		uint64_t val       = is_load ? 0ULL : get_xreg(state, rt, false);
		if (mmio_rw(mmio_ctx, bar, offset, width, !is_load, &val) != 0)
			return false;
		if (is_load)
			set_xreg(state, rt, apply_sign_ext(val, width, false, 64u), false);
		state->pc += 4u;
		return true;
	}
	if ((insn & 0x3FFFFC00u) == 0x38BFC000u) {
		unsigned int size = (insn >> 30) & 3u;
		unsigned int rt   = insn & 31u;
		uint32_t width    = 1u << size;
		uint64_t val      = 0ULL;
		if (mmio_rw(mmio_ctx, bar, offset, width, false, &val) != 0)
			return false;
		set_xreg(state, rt, apply_sign_ext(val, width, false, 64u), false);
		state->pc += 4u;
		return true;
	}

	/*
	 * 2. Single-register Load/Store (GP V==0 and SIMD/FP V==1):
	 *    - Unsigned immediate: (insn & 0x3B000000) == 0x39000000
	 *    - Unscaled immediate: (insn & 0x3B200C00) == 0x38000000
	 *    - Post-index imm9:    (insn & 0x3B200C00) == 0x38000400
	 *    - Pre-index imm9:     (insn & 0x3B200C00) == 0x38000C00
	 *    - Register offset:    (insn & 0x3B200C00) == 0x38200800
	 */
	bool single_uimm = (insn & 0x3B000000u) == 0x39000000u;
	bool single_unsc = (insn & 0x3B200C00u) == 0x38000000u;
	bool single_post = (insn & 0x3B200C00u) == 0x38000400u;
	bool single_pre  = (insn & 0x3B200C00u) == 0x38000C00u;
	bool single_reg  = (insn & 0x3B200C00u) == 0x38200800u;
	if (single_uimm || single_unsc || single_post || single_pre || single_reg) {
		unsigned int size = (insn >> 30) & 3u;
		unsigned int vbit = (insn >> 26) & 1u;
		unsigned int opc  = (insn >> 22) & 3u;
		unsigned int rn   = (insn >> 5) & 31u;
		unsigned int rt   = insn & 31u;
		bool has_wb       = single_post || single_pre;
		int64_t imm9      = (int32_t)(insn << 11) >> 23;

		if (vbit == 0u) {
			/* Exclude PRFM (size==3, opc==2) and unallocated signed encodings */
			if ((opc == 2u && size == 3u) || (opc == 3u && size >= 2u))
				return false;

			uint32_t width        = 1u << size;
			bool is_store         = (opc == 0u);
			bool sign_ext         = (opc == 2u || opc == 3u);
			unsigned int dst_bits = (opc == 3u) ? 32u : 64u;
			uint64_t val          = is_store ? get_xreg(state, rt, false) : 0ULL;

			if (mmio_rw(mmio_ctx, bar, offset, width, is_store, &val) != 0)
				return false;
			if (!is_store)
				set_xreg(state, rt, apply_sign_ext(val, width, sign_ext, dst_bits), false);
			if (has_wb) {
				uint64_t base = get_xreg(state, rn, true);
				set_xreg(state, rn, (uint64_t)((int64_t)base + imm9), true);
			}
			state->pc += 4u;
			return true;
		} else {
			/* SIMD/FP single-register B/H/S/D/Q */
			if (opc >= 2u && size != 0u)
				return false;

			bool is_128    = (size == 0u && opc >= 2u);
			bool is_load   = (opc & 1u) != 0u;
			uint32_t width = is_128 ? 16u : (1u << size);

			if (is_load) {
				uint8_t tmp[16];
				if (mmio_read_vreg(mmio_rw, mmio_ctx, bar, offset, width, tmp) != 0)
					return false;
				memcpy(state->v[rt], tmp, 16);
			} else {
				if (mmio_write_vreg(mmio_rw, mmio_ctx, bar, offset, width, state->v[rt]) != 0)
					return false;
			}
			if (has_wb) {
				uint64_t base = get_xreg(state, rn, true);
				set_xreg(state, rn, (uint64_t)((int64_t)base + imm9), true);
			}
			state->pc += 4u;
			return true;
		}
	}

	/*
	 * 3. Load/Store Pair (GP STP/LDP/STNP/LDNP/LDPSW & SIMD/FP STP/LDP/STNP/LDNP):
	 *    bits[29:27] == 101, bit[26] == V, bit[25] == 0
	 */
	if ((insn & 0x3A000000u) == 0x28000000u) {
		unsigned int opc  = (insn >> 30) & 3u;
		unsigned int vbit = (insn >> 26) & 1u;
		unsigned int mode = (insn >> 23) & 3u; /* 0=NP, 1=post, 2=signed, 3=pre */
		bool is_load      = ((insn >> 22) & 1u) != 0;
		unsigned int rt2  = (insn >> 10) & 31u;
		unsigned int rn   = (insn >> 5) & 31u;
		unsigned int rt   = insn & 31u;
		int64_t imm7      = (int32_t)(insn << 10) >> 25;

		if (opc == 3u)
			return false;

		if (vbit == 0u) {
			/* opc==1 is LDPSW (load only, not non-temporal) */
			if (opc == 1u && (!is_load || mode == 0u))
				return false;
			uint32_t width = (opc == 2u) ? 8u : 4u;
			bool sign_ext  = (opc == 1u);

			if (is_load) {
				uint64_t v1 = 0ULL, v2 = 0ULL;
				if (mmio_rw(mmio_ctx, bar, offset, width, false, &v1) != 0)
					return false;
				if (mmio_rw(mmio_ctx, bar, offset + width, width, false, &v2) != 0)
					return false;
				set_xreg(state, rt,  apply_sign_ext(v1, width, sign_ext, 64u), false);
				set_xreg(state, rt2, apply_sign_ext(v2, width, sign_ext, 64u), false);
			} else {
				uint64_t v1 = get_xreg(state, rt, false);
				uint64_t v2 = get_xreg(state, rt2, false);
				if (mmio_rw(mmio_ctx, bar, offset, width, true, &v1) != 0)
					return false;
				if (mmio_rw(mmio_ctx, bar, offset + width, width, true, &v2) != 0)
					return false;
			}
			if (mode == 1u || mode == 3u) {
				uint64_t base = get_xreg(state, rn, true);
				set_xreg(state, rn,
					 (uint64_t)((int64_t)base + imm7 * (int64_t)width), true);
			}
			state->pc += 4u;
			return true;
		} else {
			/* SIMD/FP pair: opc=0 -> 4B (S), opc=1 -> 8B (D), opc=2 -> 16B (Q) */
			uint32_t width = 4u << opc;
			if (is_load) {
				uint8_t tmp1[16], tmp2[16];
				if (mmio_read_vreg(mmio_rw, mmio_ctx, bar, offset, width, tmp1) != 0)
					return false;
				if (mmio_read_vreg(mmio_rw, mmio_ctx, bar, offset + width, width, tmp2) != 0)
					return false;
				memcpy(state->v[rt],  tmp1, 16);
				memcpy(state->v[rt2], tmp2, 16);
			} else {
				if (mmio_write_vreg(mmio_rw, mmio_ctx, bar, offset, width, state->v[rt]) != 0)
					return false;
				if (mmio_write_vreg(mmio_rw, mmio_ctx, bar, offset + width, width, state->v[rt2]) != 0)
					return false;
			}
			if (mode == 1u || mode == 3u) {
				uint64_t base = get_xreg(state, rn, true);
				set_xreg(state, rn,
					 (uint64_t)((int64_t)base + imm7 * (int64_t)width), true);
			}
			state->pc += 4u;
			return true;
		}
	}

	return false;
}

/* ------------------------------------------------------------------------- */
/* Darwin ARM64 ucontext_t bridge                                            */
/* ------------------------------------------------------------------------- */

bool cinder_bar_handle_ucontext(void *ucontext_ptr, uint32_t bar, uint64_t offset,
				cinder_bar_mmio_fn mmio_rw, void *mmio_ctx)
{
#if defined(__aarch64__)
	if (!ucontext_ptr || !mmio_rw)
		return false;
	ucontext_t *uc = (ucontext_t *)ucontext_ptr;
	_STRUCT_ARM_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
	_STRUCT_ARM_NEON_STATE64 *ns = &uc->uc_mcontext->__ns;

	struct cinder_arm64_state st;
	memcpy(st.x, ss->__x, sizeof(st.x));
	st.fp = ss->__fp;
	st.lr = ss->__lr;
	st.sp = ss->__sp;
	st.pc = ss->__pc;
	memcpy(st.v, ns->__v, sizeof(st.v));

	uint32_t insn = *(const uint32_t *)(uintptr_t)st.pc;
	if (!cinder_bar_emulate_insn(insn, bar, offset, &st, mmio_rw, mmio_ctx))
		return false;

	memcpy(ss->__x, st.x, sizeof(st.x));
	ss->__fp = st.fp;
	ss->__lr = st.lr;
	ss->__sp = st.sp;
	ss->__pc = st.pc;
	memcpy(ns->__v, st.v, sizeof(st.v));
	return true;
#else
	(void)ucontext_ptr;
	(void)bar;
	(void)offset;
	(void)mmio_rw;
	(void)mmio_ctx;
	return false;
#endif
}

/* ------------------------------------------------------------------------- */
/* Lock-free seqlock BAR region registry & SIGSEGV/SIGBUS handler chaining   */
/* ------------------------------------------------------------------------- */

struct bar_trap_slot {
	atomic_uint        seq; /* odd = writer active, even = stable snapshot */
	bool               in_use;
	uintptr_t          va_base;
	uint64_t           length;
	uint64_t           handle;
	uint32_t           bar;
	uint64_t           bar_offset;
	cinder_bar_mmio_fn mmio_rw;
	void              *mmio_ctx;
};

static pthread_mutex_t      g_trap_lock = PTHREAD_MUTEX_INITIALIZER;
static struct bar_trap_slot g_trap_slots[CINDER_BAR_TRAP_MAX_REGIONS];
static bool                 g_sig_installed = false;
static struct sigaction     g_prev_segv;
static struct sigaction     g_prev_bus;

static bool lookup_bar_region(uintptr_t addr, uint32_t *bar_out, uint64_t *off_out,
			      cinder_bar_mmio_fn *fn_out, void **ctx_out)
{
	for (unsigned int i = 0; i < CINDER_BAR_TRAP_MAX_REGIONS; i++) {
		struct bar_trap_slot *slot = &g_trap_slots[i];
		for (;;) {
			unsigned int s1 = atomic_load_explicit(&slot->seq, memory_order_acquire);
			if (s1 & 1u)
				continue;

			bool in_use            = slot->in_use;
			uintptr_t va_base      = slot->va_base;
			uint64_t length        = slot->length;
			uint32_t bar           = slot->bar;
			uint64_t bar_offset    = slot->bar_offset;
			cinder_bar_mmio_fn fn  = slot->mmio_rw;
			void *ctx              = slot->mmio_ctx;

			atomic_thread_fence(memory_order_acquire);
			unsigned int s2 = atomic_load_explicit(&slot->seq, memory_order_relaxed);
			if (s1 != s2)
				continue;

			if (in_use && fn && addr >= va_base &&
			    (uint64_t)(addr - va_base) < length) {
				*bar_out = bar;
				*off_out = bar_offset + (uint64_t)(addr - va_base);
				*fn_out  = fn;
				*ctx_out = ctx;
				return true;
			}
			break;
		}
	}
	return false;
}

#if defined(__aarch64__)
static void bar_trap_sig_handler(int sig, siginfo_t *si, void *uap)
{
	if (si && uap) {
		uintptr_t fault = (uintptr_t)si->si_addr;
		uint32_t bar = 0;
		uint64_t off = 0;
		cinder_bar_mmio_fn fn = NULL;
		void *ctx = NULL;
		if (lookup_bar_region(fault, &bar, &off, &fn, &ctx)) {
			if (cinder_bar_handle_ucontext(uap, bar, off, fn, ctx))
				return;
			ucontext_t *uc = (ucontext_t *)uap;
			uint32_t insn = *(const uint32_t *)(uintptr_t)uc->uc_mcontext->__ss.__pc;
			fprintf(stderr,
				"[cinder-bar-trap] UNHANDLED BAR%u fault insn=0x%08x off=0x%llx\n",
				bar, insn, (unsigned long long)off);
		}
	}

	struct sigaction *prev = (sig == SIGBUS) ? &g_prev_bus : &g_prev_segv;
	if ((prev->sa_flags & SA_SIGINFO) && prev->sa_sigaction) {
		prev->sa_sigaction(sig, si, uap);
		return;
	}
	if (prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN && prev->sa_handler) {
		prev->sa_handler(sig);
		return;
	}
	signal(sig, SIG_DFL);
	raise(sig);
}
#endif

static void install_signals_locked(void)
{
#if defined(__aarch64__)
	if (!g_sig_installed) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_sigaction = bar_trap_sig_handler;
		sa.sa_flags     = SA_SIGINFO;
		sigaction(SIGSEGV, &sa, &g_prev_segv);
		sigaction(SIGBUS, &sa, &g_prev_bus);
		g_sig_installed = true;
	}
#endif
}

void cinder_bar_trap_install(void)
{
	pthread_mutex_lock(&g_trap_lock);
	install_signals_locked();
	pthread_mutex_unlock(&g_trap_lock);
}

bool cinder_bar_trap_register(uintptr_t va_base, uint64_t length, uint64_t handle,
			      uint32_t bar, uint64_t bar_offset,
			      cinder_bar_mmio_fn mmio_rw, void *mmio_ctx)
{
	if (length == 0 || !mmio_rw)
		return false;

	pthread_mutex_lock(&g_trap_lock);
	install_signals_locked();

	for (unsigned int i = 0; i < CINDER_BAR_TRAP_MAX_REGIONS; i++) {
		struct bar_trap_slot *slot = &g_trap_slots[i];
		if (!slot->in_use) {
			unsigned int seq = atomic_load_explicit(&slot->seq, memory_order_relaxed);
			atomic_store_explicit(&slot->seq, seq + 1u, memory_order_release);
			slot->va_base    = va_base;
			slot->length     = length;
			slot->handle     = handle;
			slot->bar        = bar;
			slot->bar_offset = bar_offset;
			slot->mmio_rw    = mmio_rw;
			slot->mmio_ctx   = mmio_ctx;
			slot->in_use     = true;
			atomic_store_explicit(&slot->seq, seq + 2u, memory_order_release);
			pthread_mutex_unlock(&g_trap_lock);
			return true;
		}
	}

	pthread_mutex_unlock(&g_trap_lock);
	return false;
}

void cinder_bar_trap_unregister(uint64_t handle, void *mmio_ctx,
				uintptr_t *va_out, uint64_t *bytes_out)
{
	uintptr_t min_va = 0;
	uint64_t total_bytes = 0;
	bool found = false;

	pthread_mutex_lock(&g_trap_lock);
	for (unsigned int i = 0; i < CINDER_BAR_TRAP_MAX_REGIONS; i++) {
		struct bar_trap_slot *slot = &g_trap_slots[i];
		if (slot->in_use && slot->handle == handle &&
		    (mmio_ctx == NULL || slot->mmio_ctx == mmio_ctx)) {
			if (!found || slot->va_base < min_va)
				min_va = slot->va_base;
			total_bytes += slot->length;
			found = true;

			unsigned int seq = atomic_load_explicit(&slot->seq, memory_order_relaxed);
			atomic_store_explicit(&slot->seq, seq + 1u, memory_order_release);
			slot->in_use   = false;
			slot->mmio_rw  = NULL;
			slot->mmio_ctx = NULL;
			atomic_store_explicit(&slot->seq, seq + 2u, memory_order_release);
		}
	}
	pthread_mutex_unlock(&g_trap_lock);

	if (va_out)
		*va_out = found ? min_va : 0;
	if (bytes_out)
		*bytes_out = found ? total_bytes : 0;
}

void cinder_bar_trap_unregister_ctx(void *mmio_ctx)
{
	if (!mmio_ctx)
		return;

	pthread_mutex_lock(&g_trap_lock);
	for (unsigned int i = 0; i < CINDER_BAR_TRAP_MAX_REGIONS; i++) {
		struct bar_trap_slot *slot = &g_trap_slots[i];
		if (slot->in_use && slot->mmio_ctx == mmio_ctx) {
			unsigned int seq = atomic_load_explicit(&slot->seq, memory_order_relaxed);
			atomic_store_explicit(&slot->seq, seq + 1u, memory_order_release);
			slot->in_use   = false;
			slot->mmio_rw  = NULL;
			slot->mmio_ctx = NULL;
			atomic_store_explicit(&slot->seq, seq + 2u, memory_order_release);
		}
	}
	pthread_mutex_unlock(&g_trap_lock);
}
