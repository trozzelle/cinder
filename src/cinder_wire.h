/*
 * Cinder Stage 1b: cinder_wire.h
 *
 * Deepened C11 Cinder Wire v2 module: framed little-endian binary RPC over
 * AF_UNIX SOCK_STREAM between cinderd and macOS clients (libmlg_drm,
 * libhsa-runtime64, cinder-stat, and offline socketpair tests).
 *
 * Zero mac_linuxgpu or tinygpu_bridge header dependencies.
 *
 * Framing invariant for SCM_RIGHTS alignment on SOCK_STREAM:
 *   - Every message begins with one header sendmsg()/recvmsg() of exactly
 *     sizeof(struct cinder_msg_hdr) bytes; any SCM_RIGHTS fds are attached
 *     exclusively to that header sendmsg().
 *   - Whenever (hdr.flags & CINDER_FLAG_HAS_SLAB_FDS) is set on a reply,
 *     the wire payload begins with the uniform Wire v2 Slab Bundle prefix:
 *       struct cinder_slab_bundle_hdr  bundle;
 *       struct cinder_slab_desc        descs[bundle.nslab_fds]; // 1:1 with SCM_RIGHTS fds
 *       uint8_t                        op_payload[...];         // stripped view delivered to callers
 *   - Immediately after the Slab Bundle prefix (or at byte 0 when no slabs are
 *     attached), the op-specific payload bytes follow.
 */
#ifndef CINDER_WIRE_H
#define CINDER_WIRE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CINDER_WIRE_MAGIC        0x434E4452u /* "CNDR" */
#define CINDER_WIRE_VERSION      2u
#define CINDER_DEFAULT_SOCK_PATH "/tmp/cinderd.sock"
#define CINDER_LOCK_PATH_ENV     "CINDER_LOCK_PATH"
/* Last-resort lockfile location when neither CINDER_LOCK_PATH nor HOME is set; %u is the user id. */
#define CINDER_LOCK_FALLBACK_FMT "/tmp/cinderd-%u.lock"
#define CINDER_MAX_WIRE_SLABS    16u
#define CINDER_MAX_MMAP_EXTENTS  4096u
#define CINDER_MAX_PAYLOAD_BYTES (20u * 1024u * 1024u)

/* Header flags */
#define CINDER_FLAG_ASYNC        (1u << 0)
#define CINDER_FLAG_NOREPLY      (1u << 1)
#define CINDER_FLAG_HAS_SLAB_FDS (1u << 2)

/* Wire extent backing values (matches RT_LX_RANGE_CPU / RT_LX_RANGE_BAR) */
#define CINDER_RANGE_CPU         1u
#define CINDER_RANGE_BAR         2u

/* Canonical Linux asm-generic wire errno magnitudes (wire status is 0 or -CINDER_LX_*) */
#define CINDER_LX_EPERM          1
#define CINDER_LX_ENOENT         2
#define CINDER_LX_ESRCH          3
#define CINDER_LX_EINTR          4
#define CINDER_LX_EIO            5
#define CINDER_LX_ENXIO          6
#define CINDER_LX_E2BIG          7
#define CINDER_LX_ENOEXEC        8
#define CINDER_LX_EBADF          9
#define CINDER_LX_ECHILD         10
#define CINDER_LX_EAGAIN         11
#define CINDER_LX_ENOMEM         12
#define CINDER_LX_EACCES         13
#define CINDER_LX_EFAULT         14
#define CINDER_LX_EBUSY          16
#define CINDER_LX_EEXIST         17
#define CINDER_LX_EXDEV          18
#define CINDER_LX_ENODEV         19
#define CINDER_LX_ENOTDIR        20
#define CINDER_LX_EISDIR         21
#define CINDER_LX_EINVAL         22
#define CINDER_LX_ENFILE         23
#define CINDER_LX_EMFILE         24
#define CINDER_LX_ENOTTY         25
#define CINDER_LX_EFBIG          27
#define CINDER_LX_ENOSPC         28
#define CINDER_LX_ESPIPE         29
#define CINDER_LX_EROFS          30
#define CINDER_LX_EMLINK         31
#define CINDER_LX_EPIPE          32
#define CINDER_LX_EDOM           33
#define CINDER_LX_ERANGE         34
#define CINDER_LX_EDEADLK        35
#define CINDER_LX_ENAMETOOLONG   36
#define CINDER_LX_ENOSYS         38
#define CINDER_LX_ETIME          62
#define CINDER_LX_EPROTO         71
#define CINDER_LX_EOVERFLOW      75
#define CINDER_LX_ENOTSOCK       88
#define CINDER_LX_EMSGSIZE       90
#define CINDER_LX_EOPNOTSUPP     95
#define CINDER_LX_ECONNABORTED   103
#define CINDER_LX_ECONNRESET     104
#define CINDER_LX_ENOBUFS        105
#define CINDER_LX_ESHUTDOWN      108
#define CINDER_LX_ETIMEDOUT      110
#define CINDER_LX_ECONNREFUSED   111
#define CINDER_LX_EALREADY       114
#define CINDER_LX_EINPROGRESS    115
#define CINDER_LX_EDQUOT         122
#define CINDER_LX_ECANCELED      125

#if defined(__cplusplus) && __cplusplus >= 201103L
#define CINDER_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__cplusplus)
#define CINDER_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define CINDER_STATIC_ASSERT(cond, msg)
#endif

enum cinder_op {
	CINDER_OP_PING              = 0,

	/* Path 1: Linux-file DRM/KFD (rt/lx_files.h / libmlg_drm) */
	CINDER_OP_LX_IDENTITY       = 1,
	CINDER_OP_LX_OPEN           = 2,
	CINDER_OP_LX_CLOSE          = 3,
	CINDER_OP_LX_IOCTL          = 4,
	CINDER_OP_LX_MMAP           = 5,
	CINDER_OP_LX_MMAP_COMMIT    = 6,
	CINDER_OP_LX_MUNMAP         = 7,
	CINDER_OP_LX_BAR_RW         = 8,
	CINDER_OP_LX_KFD_TOPOLOGY   = 9,

	/* Daemon telemetry & introspection (AMDGPU_INFO + bridge stats + clients) */
	CINDER_OP_TELEMETRY         = 0x10,
	CINDER_OP_POWER_GET         = 0x11,
	CINDER_OP_POWER_SET         = 0x12,

	/* Path 2: Native Compute / HSA (rt/kfd_session.h / libhsa-runtime64) */
	CINDER_OP_HSA_INFO          = 0x100,
	CINDER_OP_HSA_SET_WINDOW    = 0x101,
	CINDER_OP_HSA_MEM_USAGE     = 0x102,
	CINDER_OP_HSA_BO_ALLOC      = 0x103, /* VRAM (private) or GTT (window, returns extents + slabs) */
	CINDER_OP_HSA_BO_FREE       = 0x104,
	CINDER_OP_HSA_BO_READ       = 0x105,
	CINDER_OP_HSA_BO_WRITE      = 0x106,
	CINDER_OP_HSA_BO_COPY       = 0x107,
	CINDER_OP_HSA_CODE_SYNC     = 0x108,
	CINDER_OP_HSA_QUEUE_CREATE  = 0x109,
	CINDER_OP_HSA_QUEUE_KICK    = 0x10A,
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
	CINDER_OP_IMPORT_IOSURF     = 0x200,

	/* Path 3: Native Compute / CUDA (libtinynv via cinderd_cuda) */
	CINDER_OP_CUDA_INFO           = 0x300,
	CINDER_OP_CUDA_MEM_INFO       = 0x301,
	CINDER_OP_CUDA_MALLOC         = 0x302,
	CINDER_OP_CUDA_FREE           = 0x303,
	CINDER_OP_CUDA_MEMCPY_HTOD    = 0x304,
	CINDER_OP_CUDA_MEMCPY_DTOH    = 0x305,
	CINDER_OP_CUDA_MEMCPY_DTOD    = 0x306,
	CINDER_OP_CUDA_MEMSET         = 0x307,
	CINDER_OP_CUDA_MODULE_LOAD    = 0x308,
	CINDER_OP_CUDA_MODULE_UNLOAD  = 0x309,
	CINDER_OP_CUDA_GET_KERNEL     = 0x30A,
	CINDER_OP_CUDA_LAUNCH         = 0x30B,
	CINDER_OP_CUDA_STREAM_CREATE  = 0x30C,
	CINDER_OP_CUDA_STREAM_DESTROY = 0x30D,
	CINDER_OP_CUDA_EVENT_CREATE   = 0x30E,
	CINDER_OP_CUDA_EVENT_DESTROY  = 0x30F,
	CINDER_OP_CUDA_EVENT_RECORD   = 0x310,
	CINDER_OP_CUDA_EVENT_SYNC     = 0x311,
	CINDER_OP_CUDA_GRAPH_BEGIN    = 0x312,
	CINDER_OP_CUDA_GRAPH_END      = 0x313,
	CINDER_OP_CUDA_GRAPH_LAUNCH   = 0x314,
	CINDER_OP_CUDA_GRAPH_DESTROY  = 0x315,
};

struct cinder_msg_hdr {
	uint32_t magic;
	uint16_t version;
	uint16_t op;
	uint32_t flags;
	uint32_t req_id;
	uint32_t payload_len;
	int32_t  status; /* reply: 0 or negated Linux errno (-CINDER_LX_*) */
};

struct cinder_slab_bundle_hdr {
	uint32_t nslab_fds; /* 1..CINDER_MAX_WIRE_SLABS */
	uint32_t reserved;  /* 0 */
};

struct cinder_slab_desc {
	uint32_t slab_id;
	uint32_t reserved;
	uint64_t slab_size;
};

struct cinder_mmap_extent {
	uint32_t backing;     /* CINDER_RANGE_CPU (1) or CINDER_RANGE_BAR (2) */
	uint32_t slab_or_bar; /* slab_id for CPU, bar index for BAR */
	uint64_t offset;      /* byte offset in slab shm_fd or in BAR */
	uint64_t bytes;
};

CINDER_STATIC_ASSERT(sizeof(struct cinder_msg_hdr) == 24,
		     "cinder_msg_hdr must be 24 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_slab_bundle_hdr) == 8,
		     "cinder_slab_bundle_hdr must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_slab_desc) == 16,
		     "cinder_slab_desc must be 16 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_mmap_extent) == 24,
		     "cinder_mmap_extent must be 24 bytes");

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

/*
 * Wire v2 LX_MMAP op-specific reply payload (after uniform Slab Bundle strip):
 *   struct cinder_lx_mmap_resp
 *   struct cinder_mmap_extent[nextents]
 */
struct cinder_lx_mmap_resp {
	uint64_t handle;    /* rt_lx_map_info.type */
	uint64_t length;
	uint32_t backing;
	uint32_t cache;
	uint32_t reserved;  /* 0 (was nslab_fds in Wire v1) */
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
#define CINDER_SENSOR_POWER_CAP_VALID (1u << 7)
#define CINDER_SENSOR_FAN_VALID       (1u << 8)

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
	uint16_t power_cap_w;         /* active sustained PPT limit (W) */
	uint16_t power_cap_default_w; /* stock VBIOS sustained PPT limit (W) */
	uint16_t fan_rpm;             /* current fan speed (RPM) */
	uint8_t  fan_pwm_pct;         /* current fan PWM duty (0..100%) */
	uint8_t  reserved_tail_pad;
	uint64_t reserved_tail[3];
};

CINDER_STATIC_ASSERT(sizeof(struct cinder_telemetry_resp) == 376,
		     "cinder_telemetry_resp size must be 376 bytes");

/* ------------------------------------------------------------------------- */
/* Daemon power & acoustic management payloads (CINDER_OP_POWER_GET / SET)   */
/* ------------------------------------------------------------------------- */

#define CINDER_POWER_MAX_FAN_CURVE_POINTS 5u

/* Hardware capability bits (cinder_power_state_resp.caps_mask) */
#define CINDER_POWER_CAP_POWER_LIMIT      (1u << 0)
#define CINDER_POWER_CAP_POWER_NOW        (1u << 1)
#define CINDER_POWER_CAP_FAN_RPM          (1u << 2)
#define CINDER_POWER_CAP_FAN_PWM          (1u << 3)
#define CINDER_POWER_CAP_OVERDRIVE        (1u << 4)
#define CINDER_POWER_CAP_ACOUSTIC_LIMIT   (1u << 5)
#define CINDER_POWER_CAP_ACOUSTIC_TARGET  (1u << 6)
#define CINDER_POWER_CAP_FAN_TARGET_TEMP  (1u << 7)
#define CINDER_POWER_CAP_FAN_MIN_PWM      (1u << 8)
#define CINDER_POWER_CAP_ZERO_RPM         (1u << 9)
#define CINDER_POWER_CAP_FAN_CURVE        (1u << 10)

/* Controllable field bits (set_mask / reset_mask / persisted_mask) */
#define CINDER_POWER_FIELD_POWER_LIMIT     (1u << 0)
#define CINDER_POWER_FIELD_ACOUSTIC_LIMIT  (1u << 1)
#define CINDER_POWER_FIELD_ACOUSTIC_TARGET (1u << 2)
#define CINDER_POWER_FIELD_FAN_TARGET_TEMP (1u << 3)
#define CINDER_POWER_FIELD_FAN_MIN_PWM     (1u << 4)
#define CINDER_POWER_FIELD_ZERO_RPM        (1u << 5)
#define CINDER_POWER_FIELD_FAN_CURVE       (1u << 6)
#define CINDER_POWER_FIELD_ALL_FAN         (CINDER_POWER_FIELD_ACOUSTIC_LIMIT | \
					    CINDER_POWER_FIELD_ACOUSTIC_TARGET | \
					    CINDER_POWER_FIELD_FAN_TARGET_TEMP | \
					    CINDER_POWER_FIELD_FAN_MIN_PWM | \
					    CINDER_POWER_FIELD_ZERO_RPM | \
					    CINDER_POWER_FIELD_FAN_CURVE)
#define CINDER_POWER_FIELD_ALL             (CINDER_POWER_FIELD_POWER_LIMIT | \
					    CINDER_POWER_FIELD_ALL_FAN)

/* Active configuration source bits (cinder_power_state_resp.source_mask) */
#define CINDER_POWER_SRC_BOOT_DEFAULT      (1u << 0)
#define CINDER_POWER_SRC_SAVED_CONFIG      (1u << 1)
#define CINDER_POWER_SRC_CLI_OVERRIDE      (1u << 2)
#define CINDER_POWER_SRC_LIVE_RPC          (1u << 3)

/* POWER_SET request flags */
#define CINDER_POWER_SET_FLAG_PERSIST            (1u << 0)
#define CINDER_POWER_SET_FLAG_ALLOW_OVER_DEFAULT (1u << 1)

struct cinder_power_range_u32 {
	uint32_t current;
	uint32_t min;
	uint32_t max;
};

struct cinder_power_fan_curve_point {
	uint16_t temp_c;
	uint16_t pwm_pct;
};

struct cinder_power_state_resp {
	uint32_t caps_mask;
	uint32_t source_mask;
	uint32_t persisted_mask;
	int32_t  persist_err;            /* 0 or -CINDER_LX_* if save failed */
	uint32_t power_now_w;
	uint32_t power_limit_current_w;
	uint32_t power_limit_default_w;
	uint32_t power_limit_min_w;
	uint32_t power_limit_max_w;
	uint32_t fan_rpm;
	uint32_t fan_pwm_pct;            /* 0..100 */
	uint32_t fan_pwm_raw;            /* 0..255 */
	struct cinder_power_range_u32 acoustic_limit_rpm;
	struct cinder_power_range_u32 acoustic_target_rpm;
	struct cinder_power_range_u32 fan_target_temp_c;
	struct cinder_power_range_u32 fan_min_pwm_pct;
	struct cinder_power_range_u32 zero_rpm_enable;
	uint32_t fan_curve_count;        /* 0..5 */
	uint32_t fan_curve_temp_min;
	uint32_t fan_curve_temp_max;
	uint32_t fan_curve_pwm_min;
	uint32_t fan_curve_pwm_max;
	uint32_t reserved0;
	struct cinder_power_fan_curve_point fan_curve[CINDER_POWER_MAX_FAN_CURVE_POINTS];
	char     config_path[256];       /* NUL-terminated active power.json path, or "" */
	uint64_t reserved_tail[4];
};

struct cinder_power_set_req {
	uint32_t set_mask;
	uint32_t reset_mask;
	uint32_t flags;
	uint32_t power_limit_w;
	uint32_t acoustic_limit_rpm;
	uint32_t acoustic_target_rpm;
	uint32_t fan_target_temp_c;
	uint32_t fan_min_pwm_pct;
	uint32_t zero_rpm_enable;
	uint32_t fan_curve_count;
	struct cinder_power_fan_curve_point fan_curve[CINDER_POWER_MAX_FAN_CURVE_POINTS];
	uint32_t reserved[5];
};

CINDER_STATIC_ASSERT(sizeof(struct cinder_power_range_u32) == 12,
		     "cinder_power_range_u32 must be 12 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_power_fan_curve_point) == 4,
		     "cinder_power_fan_curve_point must be 4 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_power_state_resp) == 440,
		     "cinder_power_state_resp must be 440 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_power_set_req) == 80,
		     "cinder_power_set_req must be 80 bytes");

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
	uint32_t domain;   /* CINDER_HSA_DOMAIN_GTT, _VRAM, or _VRAM_HOSTABLE */
	uint32_t reserved;
};

/*
 * Wire v2 HSA_BO_ALLOC op-specific reply payload (after uniform Slab Bundle strip):
 *   struct cinder_hsa_bo_alloc_resp
 *   struct cinder_mmap_extent[nextents]  (GTT only)
 */
struct cinder_hsa_bo_alloc_resp {
	uint64_t handle;
	uint64_t gpu_va;
	uint64_t size;
	uint32_t reserved; /* 0 (was nslab_fds in Wire v1) */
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

/* ------------------------------------------------------------------------- */
/* Path 3: Native Compute / CUDA payloads (0x300..0x315)                     */
/* ------------------------------------------------------------------------- */

#define CINDER_CUDA_MAX_KERNEL_PARAMS 64u
#define CINDER_CUDA_MAX_CHUNK_BYTES   (16u * 1024u * 1024u)

struct cinder_cuda_info_resp {
	uint16_t vendor_id;
	uint16_t device_id;
	uint8_t  revision_id;
	uint8_t  reserved0[3];
	uint32_t cc_major;
	uint32_t cc_minor;
	uint32_t sm_count;
	uint32_t warp_size;
	uint32_t max_threads_per_block;
	uint32_t max_shared_per_block;
	uint32_t max_shared_per_sm;
	uint32_t reserved1;
	uint64_t total_mem;
	uint64_t reserved_tail[2];
	char     name[256];
};

struct cinder_cuda_mem_info_resp {
	uint64_t free_bytes;
	uint64_t total_bytes;
};

struct cinder_cuda_malloc_req {
	uint64_t nbytes;
};

struct cinder_cuda_malloc_resp {
	uint64_t devptr;
};

struct cinder_cuda_free_req {
	uint64_t devptr;
};

struct cinder_cuda_handle_req {
	uint64_t handle;
};

struct cinder_cuda_handle_resp {
	uint64_t handle;
};

struct cinder_cuda_create_req {
	uint32_t flags;
	uint32_t reserved;
};

/* Followed by `nbytes` bytes of host data (<= CINDER_CUDA_MAX_CHUNK_BYTES). */
struct cinder_cuda_memcpy_htod_req {
	uint64_t stream_id;
	uint64_t dst_devptr;
	uint64_t nbytes;
};

/* Reply payload is `nbytes` raw bytes (<= CINDER_CUDA_MAX_CHUNK_BYTES). */
struct cinder_cuda_memcpy_dtoh_req {
	uint64_t stream_id;
	uint64_t src_devptr;
	uint64_t nbytes;
};

struct cinder_cuda_memcpy_dtod_req {
	uint64_t stream_id;
	uint64_t dst_devptr;
	uint64_t src_devptr;
	uint64_t nbytes;
};

struct cinder_cuda_memset_req {
	uint64_t stream_id;
	uint64_t dst_devptr;
	uint64_t nbytes;
	uint32_t value;
	uint32_t reserved;
};

/* Followed by `nbytes` bytes of raw cubin ELF (<= CINDER_CUDA_MAX_CHUNK_BYTES). */
struct cinder_cuda_module_load_req {
	uint64_t nbytes;
};

/* Followed by `name_len` UTF-8 bytes (no trailing NUL required). */
struct cinder_cuda_get_kernel_req {
	uint64_t module_id;
	uint32_t name_len;
	uint32_t reserved;
};

struct cinder_cuda_param_desc {
	uint32_t offset;
	uint32_t size;
};

struct cinder_cuda_get_kernel_resp {
	uint64_t                      kernel_id;
	uint32_t                      num_params;
	uint32_t                      param_base;
	uint32_t                      regs;
	uint32_t                      static_smem;
	uint32_t                      max_threads;
	uint32_t                      reserved;
	struct cinder_cuda_param_desc params[CINDER_CUDA_MAX_KERNEL_PARAMS];
};

/* Followed by `params_len` bytes of packed kernel arguments. */
struct cinder_cuda_launch_req {
	uint64_t stream_id;
	uint64_t kernel_id;
	uint32_t gx;
	uint32_t gy;
	uint32_t gz;
	uint32_t bx;
	uint32_t by;
	uint32_t bz;
	uint32_t dyn_smem;
	uint32_t params_len;
};

struct cinder_cuda_event_record_req {
	uint64_t event_id;
	uint64_t stream_id;
};

struct cinder_cuda_graph_begin_req {
	uint64_t stream_id;
	uint32_t mode;
	uint32_t reserved;
};

struct cinder_cuda_graph_launch_req {
	uint64_t graph_id;
	uint64_t stream_id;
};

CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_info_resp) == 320,
		     "cinder_cuda_info_resp must be 320 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_mem_info_resp) == 16,
		     "cinder_cuda_mem_info_resp must be 16 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_malloc_req) == 8,
		     "cinder_cuda_malloc_req must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_malloc_resp) == 8,
		     "cinder_cuda_malloc_resp must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_free_req) == 8,
		     "cinder_cuda_free_req must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_handle_req) == 8,
		     "cinder_cuda_handle_req must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_handle_resp) == 8,
		     "cinder_cuda_handle_resp must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_create_req) == 8,
		     "cinder_cuda_create_req must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_memcpy_htod_req) == 24,
		     "cinder_cuda_memcpy_htod_req must be 24 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_memcpy_dtoh_req) == 24,
		     "cinder_cuda_memcpy_dtoh_req must be 24 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_memcpy_dtod_req) == 32,
		     "cinder_cuda_memcpy_dtod_req must be 32 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_memset_req) == 32,
		     "cinder_cuda_memset_req must be 32 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_module_load_req) == 8,
		     "cinder_cuda_module_load_req must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_get_kernel_req) == 16,
		     "cinder_cuda_get_kernel_req must be 16 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_param_desc) == 8,
		     "cinder_cuda_param_desc must be 8 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_get_kernel_resp) == 544,
		     "cinder_cuda_get_kernel_resp must be 544 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_launch_req) == 48,
		     "cinder_cuda_launch_req must be 48 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_event_record_req) == 16,
		     "cinder_cuda_event_record_req must be 16 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_graph_begin_req) == 16,
		     "cinder_cuda_graph_begin_req must be 16 bytes");
CINDER_STATIC_ASSERT(sizeof(struct cinder_cuda_graph_launch_req) == 16,
		     "cinder_cuda_graph_launch_req must be 16 bytes");

/* ------------------------------------------------------------------------- */
/* Cinder Wire Module Interface: Codec & Inline-16 Extent Coalescer (5)      */
/* ------------------------------------------------------------------------- */

enum cinder_errno_dir {
	CINDER_ERRNO_HOST_TO_WIRE = 0, /* Darwin host errno -> Linux wire errno (sign-preserving) */
	CINDER_ERRNO_WIRE_TO_HOST = 1, /* Linux wire errno -> Darwin host errno (sign-preserving) */
};

/* Adapter decoupling Cinder Wire from DART Slab Pool / tinygpu_bridge */
struct cinder_slab_ops {
	void *ctx;
	int (*va_to_slab)(void *ctx, const void *va,
			  uint32_t *slab_id_out, uint64_t *slab_off_out,
			  uint64_t *slab_rem_out);
	int (*slab_fd)(void *ctx, uint32_t slab_id, size_t *slab_size_out);
};

#define CINDER_EXTENTS_INLINE_CAP 16u

/* Stack-allocatable extent coalescer: zero heap alloc for <= 16 coalesced extents. */
struct cinder_extents {
	struct cinder_mmap_extent    *items;
	uint32_t                      count;
	uint32_t                      slab_mask;
	int32_t                       err; /* sticky first negative Linux wire errno */
	/* Private fields owned by Cinder Wire implementation */
	uint32_t                      cap_;
	const struct cinder_slab_ops *slab_ops_;
	struct cinder_mmap_extent     inline_buf_[CINDER_EXTENTS_INLINE_CAP];
};

/* 1. Bidirectional sign-preserving Darwin <-> Linux errno translation (INT32_MIN-safe). */
int32_t cinder_wire_errno(int32_t err, enum cinder_errno_dir dir);

/* 2. Thread-safe, INT32_MIN-safe formatter for Linux wire status (0, <0, or >0). */
const char *cinder_wire_strerror(int32_t wire_status, char *buf, size_t bufsz);

/* 3-5. Extent coalescer lifecycle & range push (coalesces before capacity check). */
void    cinder_extents_init(struct cinder_extents *ext, const struct cinder_slab_ops *slab_ops);
int32_t cinder_extents_add(struct cinder_extents *ext, uint32_t backing, uint32_t bar,
			   uint64_t addr_or_off, uint64_t bytes);
void    cinder_extents_destroy(struct cinder_extents *ext);

/* ------------------------------------------------------------------------- */
/* Cinder Wire Module Interface: Daemon Peer Seam (3)                        */
/* ------------------------------------------------------------------------- */

struct cinder_peer; /* opaque per-connection daemon handle */

struct cinder_peer_callbacks {
	/* Optional; called on serving thread after peer init and before first recv. */
	void (*on_open)(struct cinder_peer *peer, void *user_ctx);

	/* Required; called per validated request frame. payload is owned by Cinder Wire
	 * and valid only for the duration of on_request (NULL if hdr->payload_len == 0). */
	void (*on_request)(struct cinder_peer *peer,
			   const struct cinder_msg_hdr *hdr,
			   const uint8_t *payload,
			   void *user_ctx);

	/* Optional; called after peer is marked closed + shutdown(fd, SHUT_RDWR), BEFORE
	 * closing fd or destroying write_lock. Safe window to join async workers. */
	void (*on_disconnect)(struct cinder_peer *peer, int32_t reason, void *user_ctx);
};

struct cinder_reply_spec {
	uint16_t    op;
	uint32_t    req_id;
	uint32_t    flags;     /* extra flags; CINDER_FLAG_HAS_SLAB_FDS managed internally */
	int32_t     status;    /* 0 or negated Linux wire errno (-CINDER_LX_*) */
	const void *part0;     /* optional fixed op response struct */
	uint32_t    part0_len;
	const void *part1;     /* optional variable tail (extents[], ioctl reply, BO bytes) */
	uint32_t    part1_len;
	uint32_t    slab_mask; /* bitmask of CPU slab IDs referenced by this reply (0 if none) */
};

/* 6. Own accepted/socketpair fd, run framed recv loop with reusable scratch buffer,
 *    enforce two-phase teardown via on_disconnect, then close fd and release peer. */
int32_t cinder_peer_serve(int fd,
			  const struct cinder_slab_ops *slab_ops,
			  const struct cinder_peer_callbacks *cb,
			  void *user_ctx);

/* 7. Thread-safe serialized scatter-gather reply with lazy sent_slabs_mask diffing,
 *    Wire v2 Slab Bundle prefixing, and SCM_RIGHTS delivery. Zero bytes written on
 *    pre-send slab/bounds error. */
int32_t cinder_peer_reply(struct cinder_peer *peer, const struct cinder_reply_spec *spec);

/* 7b. Convenience wrapper around cinder_peer_reply() for single-part replies without slabs. */
int32_t cinder_peer_reply_simple(struct cinder_peer *peer, uint16_t op,
				 uint32_t req_id, int32_t status,
				 const void *payload, uint32_t payload_len);

/* 8. Thread-safe, idempotent cancellation (marks closed + shutdown(fd, SHUT_RDWR)). */
void cinder_peer_shutdown(struct cinder_peer *peer);

/* ------------------------------------------------------------------------- */
/* Cinder Wire Module Interface: Client Seam (7)                             */
/* ------------------------------------------------------------------------- */

struct cinder_client; /* opaque client session handle */

#define CINDER_CLIENT_SYNC_ONLY (1u << 0) /* no reader thread; single-threaded sync I/O */
#define CINDER_CLIENT_ADOPT_FD  (1u << 1) /* adopt opts->adopted_fd instead of dialing */

struct cinder_client_opts {
	const char *sock_path;      /* NULL/empty -> $CINDER_SOCKET or CINDER_DEFAULT_SOCK_PATH */
	int         adopted_fd;     /* used only when flags & CINDER_CLIENT_ADOPT_FD */
	uint32_t    flags;          /* CINDER_CLIENT_* bitmask */
	uint32_t    timeout_ms;     /* > 0: SO_RCVTIMEO/SO_SNDTIMEO (sync) or per-call wait/SO_SNDTIMEO (async); both return -CINDER_LX_ETIMEDOUT */
	uint32_t    sock_buf_bytes; /* 0: 4 MiB (async) or OS default (sync) */
};

struct cinder_rpc_req {
	uint16_t    op;
	uint32_t    flags;     /* 0, CINDER_FLAG_ASYNC, or CINDER_FLAG_NOREPLY */
	const void *part0;     /* optional request head */
	uint32_t    part0_len;
	const void *part1;     /* optional request tail (ioctl frame, BO write data) */
	uint32_t    part1_len;
};

struct cinder_rpc_reply {
	int32_t  status;      /* OUT: daemon hdr.status (0 or -CINDER_LX_*) */
	uint32_t flags;       /* OUT: reply hdr.flags */
	uint32_t payload_len; /* OUT: op-specific payload bytes (Slab Bundle stripped) */
	uint8_t *part0;       /* IN/OUT: caller buffer if part0_cap > 0; else malloc'd (caller free()) */
	uint32_t part0_cap;   /* IN: caller head capacity (0 => heap alloc mode) */
	uint8_t *part1;       /* IN: optional caller tail buffer (used when part0_cap > 0) */
	uint32_t part1_cap;   /* IN: caller tail capacity */
};

#define CINDER_MAP_ROLLBACK_UNMAP        0u        /* munmap mapped prefix on partial failure */
#define CINDER_MAP_ROLLBACK_RESTORE_NONE (1u << 0) /* restore PROT_NONE over fixed_target on failure */

struct cinder_map_req {
	void                            *fixed_target; /* NULL = reserve VA; non-NULL = MAP_FIXED */
	uint64_t                         length;       /* total byte length (> 0) */
	int                              prot;         /* host POSIX PROT_READ | PROT_WRITE */
	uint32_t                         flags;        /* CINDER_MAP_ROLLBACK_* */
	const struct cinder_mmap_extent *extents;      /* array of CINDER_RANGE_CPU extents */
	uint32_t                         nextents;     /* 1..CINDER_MAX_MMAP_EXTENTS */
};

/* 9. Connect (or adopt connected fd when CINDER_CLIENT_ADOPT_FD is set).
 *    opts == NULL uses defaults (multiplexed async connection to CINDER_SOCKET). */
int32_t cinder_client_open(const struct cinder_client_opts *opts, struct cinder_client **out);

/* 10. Full scatter-gather / 2-part-reply / NOREPLY / heap-alloc RPC entry point.
 *     Returns 0 when a valid wire reply arrived (inspect rep->status) or on NOREPLY send;
 *     returns negative Linux wire errno on transport/protocol/buffer-overflow failure. */
int32_t cinder_client_call_ex(struct cinder_client *cli,
			      const struct cinder_rpc_req *req,
			      struct cinder_rpc_reply *rep);

/* 11. 90% fixed-struct synchronous RPC helper (flags = 0).
 *     Returns 0 on success, or negative Linux wire errno on transport or daemon error. */
int32_t cinder_client_call(struct cinder_client *cli, uint16_t op,
			   const void *req, uint32_t req_len,
			   void *resp, uint32_t resp_len);

/* 11b. Zero-malloc BAR MMIO read/write helper over CINDER_OP_LX_BAR_RW.
 *      Writes use CINDER_FLAG_NOREPLY; returns 0 on success or -1 on failure. */
int     cinder_client_bar_rw(struct cinder_client *cli, uint32_t bar,
			     uint64_t offset, uint32_t width,
			     bool is_write, uint64_t *val);

/* 12. One-shot sync RPC (connect -> call -> close) with timeout, no reader thread. */
int32_t cinder_rpc_once(const char *sock_path, uint32_t timeout_ms, uint16_t op,
			const void *req, uint32_t req_len,
			void *resp, uint32_t resp_len);

/* 13. Pre-validated contiguous CPU slab extent stitching via MAP_SHARED | MAP_FIXED. */
int32_t cinder_client_map(struct cinder_client *cli,
			  const struct cinder_map_req *req,
			  void **va_out);

/* 14. True once the client transport has disconnected or hit a fatal framing error. */
bool cinder_client_is_gone(const struct cinder_client *cli);

/* 15. Mark closing, wake waiters with -CINDER_LX_ENODEV, shut down socket, join reader thread,
 *     wait for active callers to drain, close cached slab fds, and free client. Safe with NULL. */
void cinder_client_close(struct cinder_client *cli);

/* 16. Bind and listen on an AF_UNIX SOCK_STREAM socket with mode 0600 created under a
 *     mutex-serialized temporary process-wide umask(0077) (refuses to unlink existing non-socket
 *     paths or sockets owned by another UID). Returns fd >= 0 or -1 with errno. */
int cinder_wire_listen_unix(const char *sock_path, int backlog);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_WIRE_H */
