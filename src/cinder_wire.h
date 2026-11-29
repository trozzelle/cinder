/*
 * Cinder Stage 1b: cinder_wire.h
 *
 * Framed little-endian binary RPC over AF_UNIX SOCK_STREAM between cinderd
 * and macOS client libraries (mlg_transport_cinder, transport_cinder).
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
#define CINDER_DEFAULT_LOCK_PATH "/tmp/cinderd.sock.lock"
#define CINDER_MAX_WIRE_SLABS    16u
#define CINDER_MAX_MMAP_EXTENTS  4096u
#define CINDER_MAX_PAYLOAD_BYTES (20u * 1024u * 1024u)

/* Header flags */
#define CINDER_FLAG_ASYNC        (1u << 0)
#define CINDER_FLAG_NOREPLY      (1u << 1)
#define CINDER_FLAG_HAS_SLAB_FDS (1u << 2)

enum cinder_op {
	CINDER_OP_PING             = 0,

	/* Path 1: Linux-file DRM/KFD (rt/lx_files.h / libmlg_drm) */
	CINDER_OP_LX_IDENTITY      = 1,
	CINDER_OP_LX_OPEN          = 2,
	CINDER_OP_LX_CLOSE         = 3,
	CINDER_OP_LX_IOCTL         = 4,
	CINDER_OP_LX_MMAP          = 5,
	CINDER_OP_LX_MMAP_COMMIT   = 6,
	CINDER_OP_LX_MUNMAP        = 7,
	CINDER_OP_LX_BAR_RW        = 8,
	CINDER_OP_LX_KFD_TOPOLOGY  = 9,

	/* Daemon telemetry & introspection (AMDGPU_INFO + bridge stats + clients) */
	CINDER_OP_TELEMETRY        = 0x10,

	/* Path 2: Native Compute / HSA (rt/kfd_session.h / libhsa-runtime64) */
	CINDER_OP_HSA_INFO         = 0x100,
	CINDER_OP_HSA_SET_WINDOW   = 0x101,
	CINDER_OP_HSA_MEM_USAGE    = 0x102,
	CINDER_OP_HSA_BO_ALLOC     = 0x103, /* VRAM (private) or GTT (window, returns extents + slab fds) */
	CINDER_OP_HSA_BO_FREE      = 0x104,
	CINDER_OP_HSA_BO_READ      = 0x105,
	CINDER_OP_HSA_BO_WRITE     = 0x106,
	CINDER_OP_HSA_BO_COPY      = 0x107,
	CINDER_OP_HSA_CODE_SYNC    = 0x108,
	CINDER_OP_HSA_QUEUE_CREATE = 0x109,
	CINDER_OP_HSA_QUEUE_KICK   = 0x10A,
	CINDER_OP_HSA_QUEUE_SERVICE = 0x10B,
	CINDER_OP_HSA_QUEUE_DESTROY = 0x10C,
	CINDER_OP_HSA_EVENT_CREATE  = 0x10D,
	CINDER_OP_HSA_EVENT_DESTROY = 0x10E,
	CINDER_OP_HSA_EVENT_SET     = 0x10F,
	CINDER_OP_HSA_EVENT_WAIT    = 0x110,
	CINDER_OP_HSA_FAULT_QUERY   = 0x111,
	CINDER_OP_HSA_BAR_ENABLE    = 0x112,
	CINDER_OP_HSA_BO_MAP_CPU    = 0x113,

	/* Reserved for Stage 2 (IOSurface zero-copy) */
	CINDER_OP_IMPORT_IOSURF    = 0x200,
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

/* ------------------------------------------------------------------------- */
/* Path 1: Linux-file DRM/KFD payloads                                       */
/* ------------------------------------------------------------------------- */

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

/*
 * LX_KFD_TOPOLOGY reply payload layout:
 *   struct cinder_lx_kfd_topology_resp
 *   repeated nfiles times:
 *     struct cinder_sysfs_entry_hdr
 *     char path[path_len]   (relative to sysfs root, NUL-free)
 *     char data[data_len]   (UTF-8/ASCII attribute file contents)
 */
struct cinder_lx_kfd_topology_resp {
	uint32_t nfiles;
	uint32_t gpu_id;
};

struct cinder_sysfs_entry_hdr {
	uint16_t path_len;
	uint16_t data_len;
};

/* ------------------------------------------------------------------------- */
/* Daemon telemetry payload (CINDER_OP_TELEMETRY)                            */
/* ------------------------------------------------------------------------- */

#define CINDER_SENSOR_TEMP_VALID   (1u << 0)
#define CINDER_SENSOR_LOAD_VALID   (1u << 1)
#define CINDER_SENSOR_POWER_VALID  (1u << 2)
#define CINDER_SENSOR_SCLK_VALID   (1u << 3)
#define CINDER_SENSOR_MCLK_VALID   (1u << 4)
#define CINDER_SENSOR_VDDGFX_VALID (1u << 5)
#define CINDER_SENSOR_MEM_VALID    (1u << 6)

struct cinder_telemetry_resp {
	uint16_t vendor_id;
	uint16_t device_id;
	uint8_t  revision_id;
	uint8_t  reserved0[3];
	uint32_t sensor_valid_mask;
	uint32_t active_clients;     /* connected GPU clients (excluding self) */
	uint64_t uptime_ms;
	int32_t  gpu_temp_mc;        /* millidegrees Celsius (e.g. 42000 = 42.0 C) */
	uint32_t gpu_load_pct;       /* 0..100 */
	uint32_t gpu_power_w;        /* Watts (average or input power) */
	uint32_t gfx_sclk_mhz;
	uint32_t gfx_mclk_mhz;
	uint32_t vddgfx_mv;
	uint64_t vram_total_bytes;
	uint64_t vram_usable_bytes;
	uint64_t vram_used_bytes;
	uint64_t vis_vram_total_bytes;
	uint64_t vis_vram_used_bytes;
	uint64_t gtt_total_bytes;
	uint64_t gtt_used_bytes;
	uint64_t dart_pool_bytes;
	uint64_t dart_used_bytes;
	uint64_t dart_peak_bytes;
	uint64_t dart_alloc_count;
	uint64_t dart_free_count;
	uint64_t irq_handled_count;
	char     product_name[64];
	char     client_names[128];  /* comma-separated active client comms */
	uint64_t reserved_tail[4];
};

#if defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(struct cinder_telemetry_resp) == 376,
	      "cinder_telemetry_resp size must be 376 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__cplusplus)
_Static_assert(sizeof(struct cinder_telemetry_resp) == 376,
	       "cinder_telemetry_resp size must be 376 bytes");
#endif

/* ------------------------------------------------------------------------- */
/* Path 2: Native Compute / HSA payloads                                     */
/* ------------------------------------------------------------------------- */

#define CINDER_HSA_DOMAIN_GTT           1u
#define CINDER_HSA_DOMAIN_VRAM          2u
#define CINDER_HSA_DOMAIN_VRAM_HOSTABLE 3u

struct cinder_hsa_info_resp {
	uint64_t registry_id;
	uint32_t vendor_id;
	uint32_t device_id;
	uint32_t revision_id;
	uint32_t bdf;
	uint32_t domain;
	uint32_t gfx_major;
	uint32_t gfx_minor;
	uint32_t gfx_revision;
	uint32_t gfx_target_version;
	uint32_t compute_units;
	uint32_t shader_engines;
	uint32_t arrays_per_engine;
	uint32_t wavefront_size;
	uint32_t simd_per_cu;
	uint32_t max_waves_per_simd;
	uint32_t group_segment_bytes;
	uint32_t private_segment_bytes;
	uint32_t scratch_slots_per_cu;
	uint32_t queue_slots;
	uint32_t queue_min_packets;
	uint32_t queue_max_packets;
	uint32_t max_clock_mhz;
	uint32_t xnack;
	uint32_t sramecc;
	uint32_t xcc_count;
	uint32_t reserved0;
	uint64_t timestamp_frequency;
	uint64_t l1_bytes;
	uint64_t l2_bytes;
	uint64_t l3_bytes;
	uint64_t total_vram;
	uint64_t usable_vram;
	uint64_t visible_vram;
	uint64_t offered_window_bytes;
	uint64_t gpuvm_base;
	uint64_t gpuvm_limit;
	uint64_t max_copy_bytes;
	char     product_name[64];
	/* Encoded mlg_device_spec words (32 x uint64_t matching HSA tag 8) */
	uint32_t has_device_spec;
	uint32_t reserved1;
	uint64_t device_spec_words[32];
};

struct cinder_hsa_set_window_req {
	uint64_t base;
	uint64_t size;
};

struct cinder_hsa_mem_usage_resp {
	uint64_t total_bytes;
	uint64_t usable_bytes;
	uint64_t used_bytes;
	uint64_t free_bytes;
	uint64_t gtt_pool_bytes;
	uint64_t gtt_used_bytes;
};

struct cinder_hsa_bo_alloc_req {
	uint64_t size;
	uint64_t alignment;
	uint32_t domain;   /* CINDER_HSA_DOMAIN_GTT or _VRAM */
	uint32_t reserved;
};

/*
 * HSA_BO_ALLOC reply payload layout:
 *   struct cinder_hsa_bo_alloc_resp
 *   struct cinder_slab_desc[nslab_fds]   (GTT only, matches SCM_RIGHTS fds)
 *   struct cinder_mmap_extent[nextents]  (GTT only)
 */
struct cinder_hsa_bo_alloc_resp {
	uint64_t handle;
	uint64_t gpu_va;
	uint64_t size;
	uint32_t nslab_fds;
	uint32_t nextents;
};

struct cinder_hsa_bo_free_req {
	uint64_t handle;
};

struct cinder_hsa_bo_read_req {
	uint64_t handle;
	uint64_t offset;
	uint64_t size;
};

/* Followed immediately by `size` payload bytes */
struct cinder_hsa_bo_write_req {
	uint64_t handle;
	uint64_t offset;
	uint64_t size;
};

struct cinder_hsa_bo_copy_req {
	uint64_t src_handle;
	uint64_t src_offset;
	uint64_t dst_handle;
	uint64_t dst_offset;
	uint64_t size;
};

struct cinder_hsa_code_sync_req {
	uint32_t timeout_us;
	uint32_t reserved;
};

struct cinder_hsa_queue_create_req {
	uint64_t ring_handle;
	uint64_t metadata_handle;
	uint32_t packets;
	uint32_t reserved;
};

struct cinder_hsa_queue_create_resp {
	uint64_t queue_handle;
};

struct cinder_hsa_queue_kick_req {
	uint64_t queue_handle;
	uint64_t packet_index;
};

struct cinder_hsa_queue_service_req {
	uint64_t queue_handle;
};

struct cinder_hsa_queue_service_resp {
	uint64_t inactive_value;
	uint32_t fault_flags;
	uint32_t reserved;
	uint64_t fault_va;
};

struct cinder_hsa_queue_destroy_req {
	uint64_t queue_handle;
};

struct cinder_hsa_event_create_resp {
	uint32_t id;
	uint32_t trigger;
	uint64_t mailbox_va;
};

struct cinder_hsa_event_id_req {
	uint32_t id;
	uint32_t reserved;
};

struct cinder_hsa_event_wait_req {
	uint32_t count;
	uint32_t all;
	uint32_t timeout_ms;
	uint32_t reserved;
	uint32_t ids[64];
};

struct cinder_hsa_event_wait_resp {
	uint32_t result; /* 0 = complete, 1 = timeout, 2 = fail */
	uint32_t reserved;
};

struct cinder_hsa_fault_resp {
	uint32_t faulted;
	uint32_t reason_flags;
	uint64_t fault_va;
};

struct cinder_hsa_bar_enable_resp {
	uint32_t bar;
	uint32_t mem_flush;
	uint32_t reg_flush;
	uint32_t reserved;
	uint64_t bar_offset;
	uint64_t bytes;
	uint64_t visible_vram;
};

struct cinder_hsa_bo_map_cpu_req {
	uint64_t handle;
};

/* Followed immediately by struct cinder_mmap_extent[nextents] */
struct cinder_hsa_bo_map_cpu_resp {
	uint32_t nextents;
	uint32_t reserved;
};

#ifdef __cplusplus
}
#endif

#endif /* CINDER_WIRE_H */
