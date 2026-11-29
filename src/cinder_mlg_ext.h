/*
 * Cinder Stage 1b.3 (Track 3a): cinder_mlg_ext.h
 *
 * Cinder-specific extensions exported by libmlg_drm.dylib for libamdf/macos:
 *   - Placed MAP_FIXED mappings into a caller's PROT_NONE host reservation
 *     (for KFD GTT BOs, BAR2 doorbells, and BAR5 HDP flush pages)
 *   - Materializing cinderd's live KFD + DRM sysfs tree into a temp directory
 *     consumed verbatim by libamdf/src/gpu/umd/kfd/topology.c
 */
#ifndef CINDER_MLG_EXT_H
#define CINDER_MLG_EXT_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Drop-in mmap/munmap wrappers for KFD/DRM + anonymous PROT_NONE reservations.
 * Supports MAP_FIXED into caller reservations and superset munmap() teardown. */
void *cinder_mlg_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset);
int   cinder_mlg_munmap(void *addr, size_t length);

/* Like mlg_ioctl(), plus SYNC_IOC_FILE_INFO emulation on driver sync_file fds. */
int   cinder_mlg_ioctl(int fd, uint32_t linux_cmd, void *arg);

/* Fetch CINDER_OP_LX_KFD_TOPOLOGY from cinderd and materialize a temp sysfs
 * tree under /tmp/cinder-sysfs-XXXXXX (written into dir_out). Returns 0 on
 * success, -1 with errno set on failure. */
int   cinder_mlg_materialize_kfd_sysfs(char *dir_out, size_t dir_cap, uint32_t *gpu_id_out);
void  cinder_mlg_cleanup_kfd_sysfs(const char *dir);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_MLG_EXT_H */
