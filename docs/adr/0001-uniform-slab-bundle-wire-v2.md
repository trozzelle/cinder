# Uniform Slab Bundle Prefix in Cinder Wire v2

Status: accepted

In Wire v1, `CINDER_OP_LX_MMAP` and `CINDER_OP_HSA_BO_ALLOC` embedded `cinder_slab_desc[]` at different byte offsets inside their op-specific reply structs, forcing every client reader to hardcode a single opcode when pairing `SCM_RIGHTS` slab file descriptors and silently dropping fds on any other opcode. In Cinder Wire v2 (`CINDER_WIRE_VERSION = 2`), whenever `hdr.flags & CINDER_FLAG_HAS_SLAB_FDS` is set, the reply payload always starts with a fixed **Slab Bundle** prefix (`uint32_t nslab_fds`, `uint32_t reserved`, `struct cinder_slab_desc[nslab_fds]`) immediately followed by the op-specific payload bytes. This keeps `SCM_RIGHTS` slab delivery completely opcode-agnostic inside Cinder Wire so Path 1, Path 2, and future Stage 2 `CINDER_OP_IMPORT_IOSURF` replies share one framing and fd-caching implementation without an opcode-to-offset registry.
