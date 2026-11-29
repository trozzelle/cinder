/*
 * Cinder Stage 1b: cinder_wire.h
 *
 * Framed little-endian binary RPC over AF_UNIX SOCK_STREAM between cinderd
 * and macOS client libraries (mlg_transport_cinder, future transport_cinder).
 *
 * Framing invariant for SCM_RIGHTS alignment on SOCK_STREAM:
 *   - Every message begins with one sendmsg()/recvmsg() of exactly
 *     sizeof(struct cinder_msg_hdr) bytes; any SCM_RIGHTS fds are attached
 *     exclusively to that header sendmsg().
 *   - Immediately after the header, exactly hdr.payload_len bytes follow.
 */
#ifndef CINDER_WIRE_H
#define CINDER_WIRE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CINDER_WIRE_MAGIC        0x434E4452u /* "CNDR" */
#define CINDER_WIRE_VERSION      1u
#define CINDER_DEFAULT_SOCK_PATH "/tmp/cinderd.sock"
#define CINDER_DEFAULT_LOCK_PATH "/tmp/cinderd.lock"
#define CINDER_MAX_WIRE_SLABS    16u
#define CINDER_MAX_MMAP_EXTENTS  4096u
#define CINDER_MAX_PAYLOAD_BYTES (8u * 1024u * 1024u)

/* Header flags */
#define CINDER_FLAG_ASYNC        (1u << 0)
#define CINDER_FLAG_NOREPLY      (1u << 1)
#define CINDER_FLAG_HAS_SLAB_FDS (1u << 2)

enum cinder_op {
	CINDER_OP_PING            = 0,

	/* Path 1: Linux-file DRM/KFD (rt/lx_files.h / libmlg_drm) */
	CINDER_OP_LX_IDENTITY     = 1,
	CINDER_OP_LX_OPEN         = 2,
	CINDER_OP_LX_CLOSE        = 3,
	CINDER_OP_LX_IOCTL        = 4,
	CINDER_OP_LX_MMAP         = 5,
	CINDER_OP_LX_MMAP_COMMIT  = 6,
	CINDER_OP_LX_MUNMAP       = 7,
	CINDER_OP_LX_BAR_RW       = 8,

	/* Reserved for Stage 1b.3 (HSA) & Stage 2 (IOSurface zero-copy) */
	CINDER_OP_HSA_BASE        = 0x100,
	CINDER_OP_IMPORT_IOSURF   = 0x200,
};

struct cinder_msg_hdr {
	uint32_t magic;
	uint16_t version;
	uint16_t op;
	uint32_t flags;
	uint32_t req_id;
	uint32_t payload_len;
	int32_t  status; /* reply: 0 or negated Linux errno */
};

struct cinder_lx_identity_resp {
	uint16_t domain;
	uint8_t  bus;
	uint8_t  dev;
	uint8_t  func;
	uint8_t  revision_id;
	uint16_t vendor_id;
	uint16_t device_id;
	uint16_t subvendor_id;
	uint16_t subdevice_id;
	uint16_t reserved;
};

struct cinder_lx_open_req {
	uint32_t dev;
	uint32_t linux_flags;
};

struct cinder_lx_open_resp {
	int32_t  fd;
	uint32_t reserved;
};

struct cinder_lx_close_req {
	int32_t  fd;
	uint32_t reserved;
};

/* Followed immediately by frame_bytes of mlg_lx_frame */
struct cinder_lx_ioctl_req {
	int32_t  fd;
	uint32_t cmd;
};

/* Followed immediately by reply_bytes of mlg_lx_reply */
struct cinder_lx_ioctl_resp {
	int64_t  result;
};

struct cinder_lx_mmap_req {
	int32_t  fd;
	uint32_t prot;
	uint32_t flags;
	uint32_t reserved;
	uint64_t offset;
	uint64_t length;
};

struct cinder_slab_desc {
	uint32_t slab_id;
	uint32_t reserved;
	uint64_t slab_size;
};

struct cinder_mmap_extent {
	uint32_t backing;     /* RT_LX_RANGE_CPU (1) or RT_LX_RANGE_BAR (2) */
	uint32_t slab_or_bar; /* slab_id for CPU, bar index for BAR */
	uint64_t offset;      /* byte offset in slab shm_fd or in BAR */
	uint64_t bytes;
};

/*
 * LX_MMAP reply payload layout:
 *   struct cinder_lx_mmap_resp
 *   struct cinder_slab_desc[nslab_fds]   (matches SCM_RIGHTS fds in order)
 *   struct cinder_mmap_extent[nextents]
 */
struct cinder_lx_mmap_resp {
	uint64_t handle;    /* rt_lx_map_info.type */
	uint64_t length;
	uint32_t backing;
	uint32_t cache;
	uint32_t nslab_fds;
	uint32_t nextents;
};

struct cinder_lx_mmap_commit_req {
	uint64_t handle;
	uint64_t client_va;
};

struct cinder_lx_munmap_req {
	uint64_t handle;
};

struct cinder_lx_bar_rw_req {
	uint32_t bar;
	uint32_t width;    /* 1, 2, 4, or 8 */
	uint32_t is_write; /* 0 = read, 1 = write */
	uint32_t reserved;
	uint64_t offset;
	uint64_t value;
};

struct cinder_lx_bar_rw_resp {
	uint64_t value;
};

#ifdef __cplusplus
}
#endif

#endif /* CINDER_WIRE_H */
