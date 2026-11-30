/*
 * Cinder: cinder_bar_trap.h
 *
 * Unified ARM64 BAR Fault Trap module shared by tinygpu_bridge (daemon BAR0),
 * mlg_transport_cinder (Path 1 BAR0/BAR2/BAR5), and transport_cinder (Path 2
 * BAR0/BAR5).
 *
 * Plain C11 (extern "C") with zero mac_linuxgpu or cinder_wire dependencies:
 *   - Pure in-process ARM64 load/store instruction decoder & emulator
 *     (GP single-reg unsigned/signed + pre/post writeback, GP STP/LDP/STNP/LDNP/LDPSW,
 *     LDAR/STLR/LDAPR/LDAPUR/STLUR, SIMD/FP single-reg B/H/S/D/Q + pre/post writeback,
 *     SIMD/FP STP/LDP/STNP/LDNP S/D/Q).
 *   - Direct ucontext_t helper for callers owning a custom crash_handler
 *     (cinderd / tinygpu_bridge).
 *   - Lock-free seqlock BAR region registry + SIGSEGV/SIGBUS handler chaining
 *     for client libraries (libmlg_drm, libhsa-runtime64).
 */
#ifndef CINDER_BAR_TRAP_H
#define CINDER_BAR_TRAP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CINDER_BAR_TRAP_MAX_REGIONS 128u

/*
 * MMIO adapter callback invoked for each 1-, 2-, 4-, or 8-byte access
 * (128-bit SIMD Q accesses are split into two 8-byte calls at offset and offset + 8).
 * Return 0 on success, non-zero on failure.
 */
typedef int (*cinder_bar_mmio_fn)(void *ctx, uint32_t bar, uint64_t offset,
				  uint32_t width, bool is_write, uint64_t *val);

/* Portable ARM64 register state snapshot for in-process emulation & testing. */
struct cinder_arm64_state {
	uint64_t x[29];
	uint64_t fp;
	uint64_t lr;
	uint64_t sp;
	uint64_t pc;
	uint8_t  v[32][16]; /* 32 x 128-bit SIMD/FP registers (little-endian) */
};

/*
 * Decode and emulate a single ARM64 load/store instruction against (bar, offset)
 * with an optional upper bound max_bytes on the instruction's total access span
 * (0 = unbounded).
 * On success: commits register updates and advances st->pc += 4, returns true.
 * On unsupported instruction, out-of-bounds span, offset wraparound, or mmio_rw
 * failure: leaves st untouched (including pc) and returns false.
 */
bool cinder_bar_emulate_insn_bounded(uint32_t insn, uint32_t bar, uint64_t offset,
				     uint64_t max_bytes,
				     struct cinder_arm64_state *st,
				     cinder_bar_mmio_fn mmio_rw, void *mmio_ctx);

/*
 * Unbounded wrapper around cinder_bar_emulate_insn_bounded() (max_bytes = 0).
 */
bool cinder_bar_emulate_insn(uint32_t insn, uint32_t bar, uint64_t offset,
			     struct cinder_arm64_state *state,
			     cinder_bar_mmio_fn mmio_rw, void *mmio_ctx);

/*
 * Emulate the faulting ARM64 instruction in a Darwin ucontext_t against (bar, offset)
 * with an optional upper bound max_bytes on the total access span (0 = unbounded).
 * On non-aarch64 hosts, returns false.
 */
bool cinder_bar_handle_ucontext_bounded(void *ucontext_ptr, uint32_t bar,
					uint64_t offset, uint64_t max_bytes,
					cinder_bar_mmio_fn mmio_rw, void *mmio_ctx);

/*
 * Unbounded wrapper around cinder_bar_handle_ucontext_bounded() (max_bytes = 0).
 */
bool cinder_bar_handle_ucontext(void *ucontext_ptr, uint32_t bar, uint64_t offset,
				cinder_bar_mmio_fn mmio_rw, void *mmio_ctx);

/*
 * Install the chained SIGSEGV/SIGBUS fault handler (idempotent, thread-safe).
 * Automatically invoked by cinder_bar_trap_register().
 */
void cinder_bar_trap_install(void);

/*
 * Register a PROT_NONE VA region [va_base, va_base + length) mapped to (bar, bar_offset).
 * Safe against concurrent faults via per-slot seqlock.
 * Returns false if the region table is full or arguments are invalid.
 */
bool cinder_bar_trap_register(uintptr_t va_base, uint64_t length, uint64_t handle,
			      uint32_t bar, uint64_t bar_offset,
			      cinder_bar_mmio_fn mmio_rw, void *mmio_ctx);

/*
 * Unregister all regions matching handle (and mmio_ctx if non-NULL).
 * If va_out / bytes_out are non-NULL and at least one region matched, writes the
 * lowest va_base and sum of lengths of the unregistered regions (0 if none matched).
 */
void cinder_bar_trap_unregister(uint64_t handle, void *mmio_ctx,
				uintptr_t *va_out, uint64_t *bytes_out);

/* Unregister all regions owned by mmio_ctx (e.g. connection destructor). */
void cinder_bar_trap_unregister_ctx(void *mmio_ctx);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_BAR_TRAP_H */
