# ADR 0001: Uniform Slab Bundle Prefix in Cinder Wire v2

Status: accepted

## Context

In Wire v1, `CINDER_OP_LX_MMAP` and `CINDER_OP_HSA_BO_ALLOC` embedded `cinder_slab_desc[]` at different byte offsets inside their opcode-specific reply structs, forcing every client reader to hardcode a single opcode when pairing `SCM_RIGHTS` slab file descriptors and silently dropping file descriptors on any other opcode.

## Decision

In Cinder Wire v2 (`CINDER_WIRE_VERSION = 2`), whenever `hdr.flags & CINDER_FLAG_HAS_SLAB_FDS` is set, the reply payload always starts with a fixed **Slab Bundle** prefix (`uint32_t nslab_fds`, `uint32_t reserved`, `struct cinder_slab_desc[nslab_fds]`) immediately followed by the opcode-specific payload bytes.

## Consequences

`SCM_RIGHTS` slab delivery stays completely opcode-agnostic inside Cinder Wire (`src/cinder_wire.{h,c}`), allowing Path 1 (`CINDER_OP_LX_*`), Path 2 (`CINDER_OP_HSA_*`), and any future slab-returning opcodes (such as `CINDER_OP_IMPORT_IOSURF`) to share one framing and fd-caching implementation without an opcode-to-offset registry.
