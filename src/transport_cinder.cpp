/*
 * Cinder Stage 1b.3: transport_cinder.cpp
 *
 * Implements mac_hsa::Connection and mac_hsa::discover() over cinderd's Unix
 * domain socket + lazy SCM_RIGHTS DART slab shm_fds. Drop-in replacement for
 * transport_iokit.cpp — requires zero IOKit/DriverKit calls and keeps SIP ON.
 */

#include "cinder_wire.h"
#include "host_window.h"
#include "transport.h"
#include "transport_fake.h"
#include "doorbell_gate.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/ucontext.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mac_hsa {
namespace {

constexpr uint64_t kCinderReportedDriverBuild = 267;
constexpr uint64_t kCinderDefaultMaxWindow    = 4ULL << 30;
constexpr size_t   kMaxRpcChunkBytes          = 16ULL << 20;

int send_all(int fd, const void *buf, size_t len) {
    const auto *p = static_cast<const uint8_t *>(buf);
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += size_t(n);
        len -= size_t(n);
    }
    return 0;
}

int recv_all(int fd, void *buf, size_t len) {
    auto *p = static_cast<uint8_t *>(buf);
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += size_t(n);
        len -= size_t(n);
    }
    return 0;
}

int recv_hdr_with_fds(int fd, cinder_msg_hdr *hdr, int *fds, unsigned int *nfds) {
    auto *dst = reinterpret_cast<uint8_t *>(hdr);
    size_t got = 0;
    unsigned int fcount = 0;

    while (got < sizeof(*hdr)) {
        struct iovec iov{};
        iov.iov_base = dst + got;
        iov.iov_len = sizeof(*hdr) - got;
        uint8_t cbuf[CMSG_SPACE(sizeof(int) * CINDER_MAX_WIRE_SLABS)];
        struct msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);

        ssize_t n = recvmsg(fd, &msg, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            for (unsigned int i = 0; i < fcount; ++i) close(fds[i]);
            return -1;
        }
        if (n == 0) {
            for (unsigned int i = 0; i < fcount; ++i) close(fds[i]);
            return -1;
        }
        got += size_t(n);

        for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
            if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
                size_t bytes = cm->cmsg_len - CMSG_LEN(0);
                size_t count = bytes / sizeof(int);
                const auto *in_fds = reinterpret_cast<const int *>(CMSG_DATA(cm));
                for (size_t i = 0; i < count; ++i) {
                    if (fcount < CINDER_MAX_WIRE_SLABS)
                        fds[fcount++] = in_fds[i];
                    else
                        close(in_fds[i]);
                }
            }
        }
    }

    *nfds = fcount;
    return 0;
}

hsa_status_t status_from_errno(int err) {
    if (err == 0) return HSA_STATUS_SUCCESS;
    int e = err < 0 ? -err : err;
    switch (e) {
    case ENOMEM:
    case ENOSPC: return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    case EINVAL:
    case ENOENT: return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    case EFAULT: return static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_FAULT);
    case EBUSY:
    case EAGAIN: return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    default:     return HSA_STATUS_ERROR;
    }
}

struct PendingReq {
    PendingReq            *next = nullptr;
    uint32_t               req_id = 0;
    std::condition_variable cv;
    bool                   done = false;
    int                    err = 0;
    cinder_msg_hdr         rhdr{};
    std::vector<uint8_t>   rpayload;
};

class CinderConnection;

struct BarRegion {
    std::atomic<bool> in_use{false};
    uintptr_t         va_base = 0;
    uint64_t          length = 0;
    uint64_t          bo_handle = 0;
    uint32_t          bar = 0;
    uint64_t          bar_offset = 0;
    CinderConnection *conn = nullptr;
};

constexpr size_t kMaxBarRegions = 128;
std::mutex g_bar_regions_lock;
BarRegion  g_bar_regions[kMaxBarRegions];
bool       g_bar_sig_installed = false;
struct sigaction g_prev_segv{};
struct sigaction g_prev_bus{};

class CinderConnection final : public Connection {
public:
    CinderConnection() {
        slab_fds_.fill(-1);
        power_.words[amdgpu::power::Version] = amdgpu::power::kVersion;
        power_.words[amdgpu::power::Generation] = 1;
        power_.words[amdgpu::power::Flags] = amdgpu::power::VRAMPreserved;
    }

    ~CinderConnection() override {
        {
            std::lock_guard<std::mutex> lk(g_bar_regions_lock);
            for (auto &reg : g_bar_regions) {
                if (reg.in_use.load(std::memory_order_acquire) && reg.conn == this) {
                    reg.in_use.store(false, std::memory_order_release);
                }
            }
        }
        if (hdp_page_) {
            munmap(hdp_page_, hdp_page_bytes_);
            hdp_page_ = nullptr;
        }
        if (gate_page_) {
            __atomic_store_n(&gate_page_->retired, 1u, __ATOMIC_SEQ_CST);
            __atomic_store_n(&gate_page_->open, 0u, __ATOMIC_SEQ_CST);
        }
        closeSocket();
        window_.clear();
        for (int fd : slab_fds_) {
            if (fd >= 0) close(fd);
        }
    }

    hsa_status_t connectAndInit() {
        const char *path = std::getenv("CINDER_SOCKET");
        if (!path || !path[0]) path = CINDER_DEFAULT_SOCK_PATH;

        int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return HSA_STATUS_ERROR;

        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (std::strlen(path) >= sizeof(addr.sun_path)) {
            close(fd);
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
        std::strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
        if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
            close(fd);
            return HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS;
        }

        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
        int bufsize = 4 << 20;
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsize, sizeof(bufsize));
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsize, sizeof(bufsize));

        sock_ = fd;
        reader_ = std::thread([this]() { readerLoop(); });

        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_INFO, 0, nullptr, 0, nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_info_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));

        std::memcpy(&info_, rpayload.data(), sizeof(info_));

        // Populate DeviceSnapshot & DeviceProperties
        snapshot_.registryID  = info_.registry_id;
        snapshot_.build       = kCinderReportedDriverBuild;
        snapshot_.stage       = 15;
        snapshot_.visibleVRAM = info_.visible_vram;
        snapshot_.totalVRAM   = info_.total_vram;
        snapshot_.gfxMajor    = info_.gfx_major;
        snapshot_.gfxMinor    = info_.gfx_minor;
        snapshot_.gfxRevision = info_.gfx_revision;
        snapshot_.sessionMode = ComputeSessionMode::KFD;

        std::array<uint64_t, kTopologyQueryWords> topo{};
        topo[TopologyVersion]              = 1;
        topo[TopologyGfxTargetVersion]     = info_.gfx_target_version;
        topo[TopologySimdPerCU]            = info_.simd_per_cu;
        topo[TopologyMaxWavesPerSIMD]      = info_.max_waves_per_simd;
        topo[TopologyGroupSegmentBytes]    = info_.group_segment_bytes;
        topo[TopologyPrivateSegmentBytes]  = info_.private_segment_bytes;
        topo[TopologyScratchSlotsPerCU]    = info_.scratch_slots_per_cu;
        topo[TopologyQueueSlots]           = info_.queue_slots;
        topo[TopologyQueuePackets]         = uint64_t(info_.queue_min_packets) |
                                             (uint64_t(info_.queue_max_packets) << 32);
        topo[TopologyL1CacheBytes]         = info_.l1_bytes;
        topo[TopologyL2CacheBytes]         = info_.l2_bytes;
        topo[TopologyL3CacheBytes]         = info_.l3_bytes;
        topo[TopologyMaxClockMHz]          = info_.max_clock_mhz;
        topo[TopologyTargetFeatures]       = (uint64_t(info_.xnack) & 3u) |
                                             ((uint64_t(info_.sramecc) & 3u) << 2);
        topo[TopologyXCCCount]             = info_.xcc_count;
        applyDeviceTopology(snapshot_, topo.data());

        props_.chipID             = info_.device_id;
        props_.revision           = info_.revision_id;
        props_.bdf                = info_.bdf;
        props_.domain             = info_.domain;
        props_.computeUnits       = info_.compute_units;
        props_.shaderEngines      = info_.shader_engines;
        props_.arraysPerEngine    = info_.arrays_per_engine;
        props_.timestampFrequency = info_.timestamp_frequency;
        props_.wavefrontSize      = info_.wavefront_size;
        props_.maxWavesPerCU      = info_.simd_per_cu * info_.max_waves_per_simd;
        applyDeviceTopology(props_, topo.data());
        std::memset(props_.productName, 0, sizeof(props_.productName));
        std::strncpy(props_.productName, info_.product_name, sizeof(props_.productName) - 1);

        if (info_.has_device_spec) {
            has_spec_ = true;
            std::memcpy(spec_.data(), info_.device_spec_words, sizeof(spec_));
        }

        // Reserve power-of-two host window so shared GTT BOs map at CPU VA == GPU VA
        uint64_t want = requestedHostWindow(info_.offered_window_bytes, hostMemoryBudget());
        if (want > kCinderDefaultMaxWindow) want = kCinderDefaultMaxWindow;
        if (want < 16384) want = 16384;

        uint64_t win_base = 0;
        for (uint64_t sz = want; sz >= (64ULL << 20); sz >>= 1) {
            void *probe = mmap(nullptr, size_t(sz) * 2, PROT_NONE,
                               MAP_PRIVATE | MAP_ANON, -1, 0);
            if (probe == MAP_FAILED) continue;
            uint64_t raw = uint64_t(reinterpret_cast<uintptr_t>(probe));
            uint64_t aligned = (raw + sz - 1) & ~(sz - 1);
            munmap(probe, size_t(sz) * 2);
            if (aligned < info_.gpuvm_base || aligned + sz > info_.gpuvm_limit)
                continue;
            if (window_.reserve(aligned, sz) == sz) {
                cinder_hsa_set_window_req wreq{ aligned, sz };
                cinder_msg_hdr whdr{};
                int wr = rpcCall(CINDER_OP_HSA_SET_WINDOW, 0, &wreq, sizeof(wreq),
                                 nullptr, 0, &whdr, nullptr);
                if (wr == 0 && whdr.status == 0) {
                    win_base = aligned;
                    window_size_ = sz;
                    break;
                }
                window_.clear();
            } else {
                window_.clear();
            }
        }
        if (!win_base) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t read(DeviceSnapshot &out) override {
        out = snapshot_;
        return HSA_STATUS_SUCCESS;
    }

    bool supportsBuffers() const override { return true; }
    bool supportsSharedBuffers() const override { return true; }

    hsa_status_t properties(DeviceProperties &out) override {
        out = props_;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t spec(std::array<uint64_t, kDeviceSpecDwords> &out) override {
        if (!has_spec_) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        out = spec_;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t memoryCapacity(uint64_t &out) override {
        out = info_.usable_vram ? info_.usable_vram : info_.total_vram;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t memoryAvailable(uint64_t &out) override {
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_MEM_USAGE, 0, nullptr, 0, nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_mem_usage_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
        cinder_hsa_mem_usage_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        out = resp.free_bytes;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t sharedMemoryCapacity(uint64_t &out) override {
        out = window_size_;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t allocateBuffer(uint64_t size, DeviceBuffer &out) override {
        if (!size) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        cinder_hsa_bo_alloc_req req{ size, 16384, CINDER_HSA_DOMAIN_VRAM, 0 };
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_BO_ALLOC, 0, &req, sizeof(req), nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_bo_alloc_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
        cinder_hsa_bo_alloc_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        out = { resp.handle, resp.gpu_va, resp.size };
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t freeBuffer(const DeviceBuffer &buf) override {
        if (!buf.handle) return HSA_STATUS_SUCCESS;
        uint64_t mapped_va = 0, mapped_sz = 0;
        {
            std::lock_guard<std::mutex> lk(g_bar_regions_lock);
            for (auto &reg : g_bar_regions) {
                if (reg.in_use.load(std::memory_order_acquire) &&
                    reg.conn == this && reg.bo_handle == buf.handle) {
                    if (!mapped_va) mapped_va = reg.va_base;
                    mapped_sz += reg.length;
                    reg.in_use.store(false, std::memory_order_release);
                }
            }
        }
        if (mapped_va && mapped_sz) {
            munmap(reinterpret_cast<void *>(uintptr_t(mapped_va)), size_t(mapped_sz));
            std::lock_guard<std::mutex> wlk(window_lock_);
            window_.give(mapped_va, mapped_sz);
        }
        cinder_hsa_bo_free_req req{ buf.handle };
        cinder_msg_hdr rhdr{};
        int r = rpcCall(CINDER_OP_HSA_BO_FREE, 0, &req, sizeof(req), nullptr, 0, &rhdr, nullptr);
        return status_from_errno(r ? r : rhdr.status);
    }

    hsa_status_t readBuffer(const DeviceBuffer &buf, uint64_t offset, void *dst, size_t size) override {
        if (!size) return HSA_STATUS_SUCCESS;
        auto *out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < size) {
            size_t chunk = std::min(size - done, kMaxRpcChunkBytes);
            cinder_hsa_bo_read_req req{ buf.handle, offset + done, chunk };
            cinder_msg_hdr rhdr{};
            std::vector<uint8_t> rpayload;
            int r = rpcCall(CINDER_OP_HSA_BO_READ, 0, &req, sizeof(req), nullptr, 0, &rhdr, &rpayload);
            if (r != 0 || rhdr.status != 0 || rpayload.size() < chunk)
                return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
            std::memcpy(out + done, rpayload.data(), chunk);
            done += chunk;
        }
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t writeBuffer(const DeviceBuffer &buf, uint64_t offset, const void *src, size_t size) override {
        if (!size) return HSA_STATUS_SUCCESS;
        const auto *in = static_cast<const uint8_t *>(src);
        size_t done = 0;
        while (done < size) {
            size_t chunk = std::min(size - done, kMaxRpcChunkBytes);
            cinder_hsa_bo_write_req req{ buf.handle, offset + done, chunk };
            cinder_msg_hdr rhdr{};
            int r = rpcCall(CINDER_OP_HSA_BO_WRITE, 0, &req, sizeof(req),
                            in + done, chunk, &rhdr, nullptr);
            if (r != 0 || rhdr.status != 0)
                return status_from_errno(r ? r : rhdr.status);
            done += chunk;
        }
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t invalidateCodeCaches() override {
        cinder_hsa_code_sync_req req{ 200000, 0 };
        cinder_msg_hdr rhdr{};
        int r = rpcCall(CINDER_OP_HSA_CODE_SYNC, 0, &req, sizeof(req), nullptr, 0, &rhdr, nullptr);
        return status_from_errno(r ? r : rhdr.status);
    }

    hsa_status_t allocateSharedBuffer(uint64_t size, SharedBuffer &out) override {
        if (!size) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        cinder_hsa_bo_alloc_req req{ size, 16384, CINDER_HSA_DOMAIN_GTT, 0 };
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_BO_ALLOC, 0, &req, sizeof(req), nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_bo_alloc_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));

        cinder_hsa_bo_alloc_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        size_t need = sizeof(resp) +
                      resp.nslab_fds * sizeof(cinder_slab_desc) +
                      resp.nextents * sizeof(cinder_mmap_extent);
        if (rpayload.size() < need || resp.nextents == 0) {
            cinder_hsa_bo_free_req freq{ resp.handle };
            (void)rpcCall(CINDER_OP_HSA_BO_FREE, 0, &freq, sizeof(freq), nullptr, 0, nullptr, nullptr);
            return HSA_STATUS_ERROR;
        }

        const auto *ext = reinterpret_cast<const cinder_mmap_extent *>(
            rpayload.data() + sizeof(resp) + resp.nslab_fds * sizeof(cinder_slab_desc));

        {
            std::lock_guard<std::mutex> wlk(window_lock_);
            if (!window_.take(resp.gpu_va, resp.size)) {
                cinder_hsa_bo_free_req freq{ resp.handle };
                (void)rpcCall(CINDER_OP_HSA_BO_FREE, 0, &freq, sizeof(freq), nullptr, 0, nullptr, nullptr);
                return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
            }
        }

        uint64_t dst_off = 0;
        bool ok = true;
        for (uint32_t i = 0; i < resp.nextents; ++i) {
            uint32_t sid = ext[i].slab_or_bar;
            int sfd = -1;
            {
                std::lock_guard<std::mutex> lk(lock_);
                if (sid < CINDER_MAX_WIRE_SLABS) sfd = slab_fds_[sid];
            }
            if (sfd < 0 || dst_off + ext[i].bytes > resp.size) {
                ok = false;
                break;
            }
            void *target = reinterpret_cast<void *>(uintptr_t(resp.gpu_va + dst_off));
            void *p = mmap(target, size_t(ext[i].bytes), PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_FIXED, sfd, off_t(ext[i].offset));
            if (p != target) {
                ok = false;
                break;
            }
            dst_off += ext[i].bytes;
        }

        if (!ok || dst_off != resp.size) {
            if (dst_off > 0)
                munmap(reinterpret_cast<void *>(uintptr_t(resp.gpu_va)), size_t(dst_off));
            {
                std::lock_guard<std::mutex> wlk(window_lock_);
                window_.give(resp.gpu_va, resp.size);
            }
            cinder_hsa_bo_free_req freq{ resp.handle };
            (void)rpcCall(CINDER_OP_HSA_BO_FREE, 0, &freq, sizeof(freq), nullptr, 0, nullptr, nullptr);
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        out.device = { resp.handle, resp.gpu_va, resp.size };
        out.host = reinterpret_cast<void *>(uintptr_t(resp.gpu_va));
        out.memoryType = 0;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t freeSharedBuffer(const SharedBuffer &buf) override {
        if (buf.host && buf.device.size) {
            munmap(buf.host, size_t(buf.device.size));
            std::lock_guard<std::mutex> wlk(window_lock_);
            window_.give(buf.device.address, buf.device.size);
        }
        return freeBuffer(buf.device);
    }

    bool queueSlotsExhausted() override {
        return active_queues_.load(std::memory_order_acquire) >= deviceQueueSlots(snapshot_);
    }

    hsa_status_t createQueue(const SharedBuffer &ring, const SharedBuffer &metadata,
                             uint32_t packets, uint64_t &handle) override {
        if (queueSlotsExhausted()) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        cinder_hsa_queue_create_req req{ ring.device.handle, metadata.device.handle, packets, 0 };
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_QUEUE_CREATE, 0, &req, sizeof(req),
                        nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_queue_create_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
        cinder_hsa_queue_create_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        handle = resp.queue_handle;
        active_queues_.fetch_add(1, std::memory_order_acq_rel);
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t kickQueue(uint64_t handle, uint64_t packet) override {
        cinder_hsa_queue_kick_req req{ handle, packet };
        cinder_msg_hdr rhdr{};
        int r = rpcCall(CINDER_OP_HSA_QUEUE_KICK, 0, &req, sizeof(req),
                        nullptr, 0, &rhdr, nullptr);
        return status_from_errno(r ? r : rhdr.status);
    }

    hsa_status_t serviceQueue(uint64_t handle, uint64_t &inactive) override {
        cinder_hsa_queue_service_req req{ handle };
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_QUEUE_SERVICE, 0, &req, sizeof(req),
                        nullptr, 0, &rhdr, &rpayload);
        if (r != 0) return status_from_errno(r);
        if (rpayload.size() >= sizeof(cinder_hsa_queue_service_resp)) {
            cinder_hsa_queue_service_resp resp{};
            std::memcpy(&resp, rpayload.data(), sizeof(resp));
            inactive = resp.inactive_value;
            if (resp.fault_flags & 1u) {
                std::lock_guard<std::mutex> lk(fault_lock_);
                has_fault_ = true;
                fault_.address = resp.fault_va;
                fault_.reason = (resp.fault_flags >> 1);
            }
        }
        return status_from_errno(rhdr.status);
    }

    bool memoryFault(MemoryFault &out) override {
        {
            std::lock_guard<std::mutex> lk(fault_lock_);
            if (has_fault_) {
                out = fault_;
                return true;
            }
        }
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        if (rpcCall(CINDER_OP_HSA_FAULT_QUERY, 0, nullptr, 0, nullptr, 0, &rhdr, &rpayload) == 0 &&
            rhdr.status == 0 && rpayload.size() >= sizeof(cinder_hsa_fault_resp)) {
            cinder_hsa_fault_resp resp{};
            std::memcpy(&resp, rpayload.data(), sizeof(resp));
            if (resp.faulted) {
                std::lock_guard<std::mutex> lk(fault_lock_);
                has_fault_ = true;
                fault_.address = resp.fault_va;
                fault_.reason = resp.reason_flags;
                out = fault_;
                return true;
            }
        }
        return false;
    }

    hsa_status_t destroyQueue(uint64_t handle) override {
        cinder_hsa_queue_destroy_req req{ handle };
        cinder_msg_hdr rhdr{};
        int r = rpcCall(CINDER_OP_HSA_QUEUE_DESTROY, 0, &req, sizeof(req),
                        nullptr, 0, &rhdr, nullptr);
        if (r == 0 && rhdr.status == 0)
            active_queues_.fetch_sub(1, std::memory_order_acq_rel);
        return status_from_errno(r ? r : rhdr.status);
    }

    hsa_status_t copyBuffers(const DeviceBuffer &src, uint64_t srcOffset,
                             const DeviceBuffer &dst, uint64_t dstOffset,
                             size_t size) override {
        if (!size) return HSA_STATUS_SUCCESS;
        cinder_hsa_bo_copy_req req{ src.handle, srcOffset, dst.handle, dstOffset, size };
        cinder_msg_hdr rhdr{};
        int r = rpcCall(CINDER_OP_HSA_BO_COPY, 0, &req, sizeof(req),
                        nullptr, 0, &rhdr, nullptr);
        return status_from_errno(r ? r : rhdr.status);
    }

    uint64_t maxCopyBytes() override {
        return info_.max_copy_bytes ? info_.max_copy_bytes : kWindowedCopyBytes;
    }

    hsa_status_t powerState(PowerSnapshot &out) override {
        out = power_;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t createSignalEvent(SignalEvent &out, std::string *why) override {
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_EVENT_CREATE, 0, nullptr, 0, nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_event_create_resp)) {
            if (why) *why = "cinderd signal event creation failed";
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
        }
        cinder_hsa_event_create_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        out = { resp.id, resp.trigger, resp.mailbox_va };
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t destroySignalEvent(uint32_t id) override {
        cinder_hsa_event_id_req req{ id, 0 };
        cinder_msg_hdr rhdr{};
        int r = rpcCall(CINDER_OP_HSA_EVENT_DESTROY, 0, &req, sizeof(req),
                        nullptr, 0, &rhdr, nullptr);
        return status_from_errno(r ? r : rhdr.status);
    }

    hsa_status_t setSignalEvent(uint32_t id) override {
        cinder_hsa_event_id_req req{ id, 0 };
        cinder_msg_hdr rhdr{};
        int r = rpcCall(CINDER_OP_HSA_EVENT_SET, 0, &req, sizeof(req),
                        nullptr, 0, &rhdr, nullptr);
        return status_from_errno(r ? r : rhdr.status);
    }

    hsa_status_t waitSignalEvents(const uint32_t *ids, uint32_t count, uint32_t timeoutMs,
                                  EventWaitResult &result) override {
        if (!ids || count == 0 || count > 64) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        cinder_hsa_event_wait_req req{};
        req.count = count;
        req.all = 0;
        req.timeout_ms = timeoutMs ? timeoutMs : 1u;
        std::memcpy(req.ids, ids, count * sizeof(uint32_t));
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_EVENT_WAIT, CINDER_FLAG_ASYNC, &req, sizeof(req),
                        nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_event_wait_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
        cinder_hsa_event_wait_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        result = (resp.result == 0) ? EventWaitResult::Fired : EventWaitResult::TimedOut;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t enableBarWrites(BarWrites &out, std::string *why) override {
        std::lock_guard<std::mutex> lk(bar_lock_);
        if (bar_writes_.gate) {
            out = bar_writes_;
            return HSA_STATUS_SUCCESS;
        }

        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_BAR_ENABLE, 0, nullptr, 0, nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_bar_enable_resp)) {
            if (why) *why = "cinderd HDP flush query failed";
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
        }

        cinder_hsa_bar_enable_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));

        // Allocate an open doorbell gate page (kept alive until process exit)
        void *gpage = mmap(nullptr, 16384, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANON, -1, 0);
        if (gpage == MAP_FAILED) {
            if (why) *why = "failed to allocate BAR write gate page";
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }
        auto *gate = static_cast<mlg_doorbell_gate *>(gpage);
        std::memset(gate, 0, sizeof(*gate));
        gate->open = 1u;

        // Map a PROT_NONE page for the BAR5 HDP flush registers
        void *hpage = mmap(nullptr, size_t(resp.bytes), PROT_NONE,
                           MAP_PRIVATE | MAP_ANON, -1, 0);
        if (hpage == MAP_FAILED) {
            munmap(gpage, 16384);
            if (why) *why = "failed to reserve HDP flush page";
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        ensureBarSigHandler();
        if (!registerBarRegion(uintptr_t(hpage), resp.bytes, 0, resp.bar, resp.bar_offset)) {
            munmap(hpage, size_t(resp.bytes));
            munmap(gpage, 16384);
            if (why) *why = "BAR region table exhausted";
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        gate_page_ = gate;
        hdp_page_ = hpage;
        hdp_page_bytes_ = size_t(resp.bytes);

        bar_writes_.gate        = gate;
        bar_writes_.memFlush    = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(hpage) + resp.mem_flush);
        bar_writes_.regFlush    = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(hpage) + resp.reg_flush);
        bar_writes_.visibleVRAM = resp.visible_vram;
        out = bar_writes_;
        return HSA_STATUS_SUCCESS;
    }

    BarWrites barWrites() override {
        std::lock_guard<std::mutex> lk(bar_lock_);
        return bar_writes_;
    }

    hsa_status_t allocateHostableBuffer(uint64_t size, DeviceBuffer &out) override {
        if (!size) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        cinder_hsa_bo_alloc_req req{ size, 16384, CINDER_HSA_DOMAIN_VRAM_HOSTABLE, 0 };
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_BO_ALLOC, 0, &req, sizeof(req), nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_bo_alloc_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));
        cinder_hsa_bo_alloc_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        out = { resp.handle, resp.gpu_va, resp.size };
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t mapBufferForCPU(const DeviceBuffer &buf) override {
        if (!buf.handle || !buf.address || !buf.size)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;

        cinder_hsa_bo_map_cpu_req req{ buf.handle };
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_HSA_BO_MAP_CPU, 0, &req, sizeof(req), nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_hsa_bo_map_cpu_resp))
            return status_from_errno(r ? r : (rhdr.status ? rhdr.status : -EIO));

        cinder_hsa_bo_map_cpu_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        if (resp.nextents == 0 ||
            rpayload.size() < sizeof(resp) + resp.nextents * sizeof(cinder_mmap_extent))
            return HSA_STATUS_ERROR;

        const auto *ext = reinterpret_cast<const cinder_mmap_extent *>(rpayload.data() + sizeof(resp));

        {
            std::lock_guard<std::mutex> wlk(window_lock_);
            if (!window_.take(buf.address, buf.size))
                return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        void *target = reinterpret_cast<void *>(uintptr_t(buf.address));
        void *p = mmap(target, size_t(buf.size), PROT_NONE,
                       MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
        if (p != target) {
            std::lock_guard<std::mutex> wlk(window_lock_);
            window_.give(buf.address, buf.size);
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        ensureBarSigHandler();
        uint64_t cur = 0;
        for (uint32_t i = 0; i < resp.nextents; ++i) {
            if (!registerBarRegion(uintptr_t(buf.address + cur), ext[i].bytes,
                                   buf.handle, ext[i].slab_or_bar, ext[i].offset)) {
                return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
            }
            cur += ext[i].bytes;
        }
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t barWriteWait(unsigned) override {
        return gone_.load(std::memory_order_acquire)
            ? static_cast<hsa_status_t>(HSA_STATUS_ERROR_OUT_OF_RESOURCES)
            : HSA_STATUS_SUCCESS;
    }

    int barRw(uint32_t bar, uint64_t offset, uint32_t width, bool is_write, uint64_t *val) {
        cinder_lx_bar_rw_req req{
            .bar      = bar,
            .width    = width,
            .is_write = is_write ? 1u : 0u,
            .reserved = 0,
            .offset   = offset,
            .value    = is_write ? *val : 0u,
        };
        if (is_write) {
            return rpcSendNoReply(CINDER_OP_LX_BAR_RW, &req, sizeof(req));
        }
        cinder_msg_hdr rhdr{};
        std::vector<uint8_t> rpayload;
        int r = rpcCall(CINDER_OP_LX_BAR_RW, 0, &req, sizeof(req), nullptr, 0, &rhdr, &rpayload);
        if (r != 0 || rhdr.status != 0 || rpayload.size() < sizeof(cinder_lx_bar_rw_resp))
            return -EIO;
        cinder_lx_bar_rw_resp resp{};
        std::memcpy(&resp, rpayload.data(), sizeof(resp));
        *val = resp.value;
        return 0;
    }

private:
    static void ensureBarSigHandler();

    bool registerBarRegion(uintptr_t va_base, uint64_t length, uint64_t bo_handle,
                           uint32_t bar, uint64_t bar_offset) {
        std::lock_guard<std::mutex> lk(g_bar_regions_lock);
        for (auto &reg : g_bar_regions) {
            if (!reg.in_use.load(std::memory_order_acquire)) {
                reg.va_base    = va_base;
                reg.length     = length;
                reg.bo_handle  = bo_handle;
                reg.bar        = bar;
                reg.bar_offset = bar_offset;
                reg.conn       = this;
                reg.in_use.store(true, std::memory_order_release);
                return true;
            }
        }
        return false;
    }

    int rpcSendNoReply(uint16_t op, const void *p1, size_t len1) {
        int sock = -1;
        {
            std::lock_guard<std::mutex> lk(lock_);
            if (sock_ < 0 || gone_.load(std::memory_order_acquire))
                return -ENODEV;
            sock = sock_;
        }
        cinder_msg_hdr hdr{};
        hdr.magic       = CINDER_WIRE_MAGIC;
        hdr.version     = CINDER_WIRE_VERSION;
        hdr.op          = op;
        hdr.flags       = CINDER_FLAG_NOREPLY;
        hdr.req_id      = 0;
        hdr.payload_len = uint32_t(len1);

        std::lock_guard<std::mutex> slk(send_lock_);
        int sr = send_all(sock, &hdr, sizeof(hdr));
        if (sr == 0 && len1 > 0) sr = send_all(sock, p1, len1);
        return sr == 0 ? 0 : -ENODEV;
    }
    void closeSocket() {
        gone_.store(true, std::memory_order_release);
        int fd = -1;
        {
            std::lock_guard<std::mutex> lk(lock_);
            fd = sock_;
            sock_ = -1;
        }
        if (fd >= 0) {
            shutdown(fd, SHUT_RDWR);
            close(fd);
        }
        if (reader_.joinable()) reader_.join();
    }

    void readerLoop() {
        for (;;) {
            int fd = -1;
            {
                std::lock_guard<std::mutex> lk(lock_);
                fd = sock_;
            }
            if (fd < 0) break;

            cinder_msg_hdr hdr{};
            int rfds[CINDER_MAX_WIRE_SLABS];
            unsigned int nrfds = 0;
            if (recv_hdr_with_fds(fd, &hdr, rfds, &nrfds) != 0) break;
            if (hdr.magic != CINDER_WIRE_MAGIC || hdr.version != CINDER_WIRE_VERSION ||
                hdr.payload_len > CINDER_MAX_PAYLOAD_BYTES) {
                for (unsigned int i = 0; i < nrfds; ++i) close(rfds[i]);
                break;
            }

            std::vector<uint8_t> payload(hdr.payload_len);
            if (hdr.payload_len > 0 && recv_all(fd, payload.data(), hdr.payload_len) != 0) {
                for (unsigned int i = 0; i < nrfds; ++i) close(rfds[i]);
                break;
            }

            std::lock_guard<std::mutex> lk(lock_);
            if (nrfds > 0) {
                bool paired = false;
                if (hdr.op == CINDER_OP_HSA_BO_ALLOC && hdr.status == 0 &&
                    payload.size() >= sizeof(cinder_hsa_bo_alloc_resp)) {
                    cinder_hsa_bo_alloc_resp br{};
                    std::memcpy(&br, payload.data(), sizeof(br));
                    if (br.nslab_fds == nrfds &&
                        payload.size() >= sizeof(br) + br.nslab_fds * sizeof(cinder_slab_desc)) {
                        const auto *descs = reinterpret_cast<const cinder_slab_desc *>(
                            payload.data() + sizeof(br));
                        for (unsigned int i = 0; i < nrfds; ++i) {
                            uint32_t sid = descs[i].slab_id;
                            if (sid < CINDER_MAX_WIRE_SLABS) {
                                if (slab_fds_[sid] >= 0) close(slab_fds_[sid]);
                                slab_fds_[sid] = rfds[i];
                            } else {
                                close(rfds[i]);
                            }
                        }
                        paired = true;
                    }
                }
                if (!paired) {
                    for (unsigned int i = 0; i < nrfds; ++i) close(rfds[i]);
                }
            }

            PendingReq *match = nullptr;
            for (PendingReq **link = &pending_; *link; link = &(*link)->next) {
                if ((*link)->req_id == hdr.req_id) {
                    match = *link;
                    *link = match->next;
                    break;
                }
            }
            if (match) {
                match->rhdr = hdr;
                match->rpayload = std::move(payload);
                match->err = 0;
                match->done = true;
                match->cv.notify_one();
            }
        }

        gone_.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(lock_);
        while (pending_) {
            PendingReq *p = pending_;
            pending_ = p->next;
            p->err = -ENODEV;
            p->done = true;
            p->cv.notify_one();
        }
    }

    int rpcCall(uint16_t op, uint32_t flags,
                const void *p1, size_t len1,
                const void *p2, size_t len2,
                cinder_msg_hdr *rhdr_out, std::vector<uint8_t> *rpayload_out) {
        PendingReq req;
        int sock = -1;
        {
            std::lock_guard<std::mutex> lk(lock_);
            if (sock_ < 0 || gone_.load(std::memory_order_acquire))
                return -ENODEV;
            sock = sock_;
            uint32_t id = next_req_id_++;
            if (next_req_id_ == 0) next_req_id_ = 1;
            req.req_id = id;
            req.next = pending_;
            pending_ = &req;
        }

        cinder_msg_hdr hdr{};
        hdr.magic       = CINDER_WIRE_MAGIC;
        hdr.version     = CINDER_WIRE_VERSION;
        hdr.op          = op;
        hdr.flags       = flags;
        hdr.req_id      = req.req_id;
        hdr.payload_len = uint32_t(len1 + len2);

        int sr = 0;
        {
            std::lock_guard<std::mutex> slk(send_lock_);
            sr = send_all(sock, &hdr, sizeof(hdr));
            if (sr == 0 && len1 > 0) sr = send_all(sock, p1, len1);
            if (sr == 0 && len2 > 0) sr = send_all(sock, p2, len2);
        }

        if (sr != 0) {
            gone_.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(lock_);
            for (PendingReq **link = &pending_; *link; link = &(*link)->next) {
                if (*link == &req) {
                    *link = req.next;
                    break;
                }
            }
            return -ENODEV;
        }

        {
            std::unique_lock<std::mutex> lk(lock_);
            req.cv.wait(lk, [&]() { return req.done; });
        }

        if (req.err != 0) return req.err;
        if (rhdr_out) *rhdr_out = req.rhdr;
        if (rpayload_out) *rpayload_out = std::move(req.rpayload);
        return 0;
    }

    std::mutex lock_;
    std::mutex send_lock_;
    int sock_ = -1;
    std::thread reader_;
    std::atomic<bool> gone_{false};
    uint32_t next_req_id_ = 1;
    PendingReq *pending_ = nullptr;
    std::array<int, CINDER_MAX_WIRE_SLABS> slab_fds_{};

    cinder_hsa_info_resp info_{};
    DeviceSnapshot snapshot_{};
    DeviceProperties props_{};
    PowerSnapshot power_{};
    bool has_spec_ = false;
    std::array<uint64_t, kDeviceSpecDwords> spec_{};

    std::mutex window_lock_;
    HostWindowReservation window_;
    uint64_t window_size_ = 0;

    std::atomic<uint32_t> active_queues_{0};
    std::mutex fault_lock_;
    bool has_fault_ = false;
    MemoryFault fault_{};

    std::mutex bar_lock_;
    BarWrites bar_writes_{};
    mlg_doorbell_gate *gate_page_ = nullptr;
    void *hdp_page_ = nullptr;
    size_t hdp_page_bytes_ = 0;
};

#if defined(__aarch64__)
uint64_t get_xreg(const _STRUCT_ARM_THREAD_STATE64 *ss, unsigned int r, bool sp_ok = false) {
    if (r == 31) return sp_ok ? ss->__sp : 0;
    return (r < 29) ? ss->__x[r] : (r == 29 ? ss->__fp : ss->__lr);
}

void set_xreg(_STRUCT_ARM_THREAD_STATE64 *ss, unsigned int r, uint64_t val, bool sp_ok = false) {
    if (r == 31) {
        if (sp_ok) ss->__sp = val;
        return;
    }
    if (r < 29) ss->__x[r] = val;
    else if (r == 29) ss->__fp = val;
    else if (r == 30) ss->__lr = val;
}

bool find_bar_region(uintptr_t addr, CinderConnection **conn_out,
                     uint32_t *bar_out, uint64_t *off_out) {
    for (const auto &reg : g_bar_regions) {
        if (!reg.in_use.load(std::memory_order_acquire)) continue;
        if (addr >= reg.va_base && addr < reg.va_base + reg.length) {
            *conn_out = reg.conn;
            *bar_out  = reg.bar;
            *off_out  = reg.bar_offset + uint64_t(addr - reg.va_base);
            return true;
        }
    }
    return false;
}

void bar_fault_handler(int sig, siginfo_t *si, void *uap) {
    if (si && uap) {
        uintptr_t fault = reinterpret_cast<uintptr_t>(si->si_addr);
        CinderConnection *conn = nullptr;
        uint32_t bar = 0;
        uint64_t off = 0;
        if (find_bar_region(fault, &conn, &bar, &off) && conn) {
            auto *uc = static_cast<ucontext_t *>(uap);
            auto *ss = &uc->uc_mcontext->__ss;
            auto *ns = &uc->uc_mcontext->__ns;
            uint32_t insn = *reinterpret_cast<const uint32_t *>(uintptr_t(ss->__pc));
            bool handled = false;

            /* 1. General-purpose single-register load/store (1/2/4/8B) */
            if ((insn & 0x3B000000u) == 0x39000000u ||
                (insn & 0x3B200C00u) == 0x38200800u ||
                (insn & 0x3B200400u) == 0x38000400u ||
                (insn & 0x3B200C00u) == 0x38000000u) {
                unsigned int sz_bits = (insn >> 30) & 3u;
                unsigned int width = 1u << sz_bits;
                unsigned int opc = (insn >> 22) & 3u;
                unsigned int rt = insn & 0x1Fu;
                unsigned int rn = (insn >> 5) & 0x1Fu;
                if (opc <= 1) {
                    bool is_write = (opc == 0);
                    uint64_t v = is_write ? get_xreg(ss, rt) : 0;
                    if (conn->barRw(bar, off, width, is_write, &v) == 0 && !is_write)
                        set_xreg(ss, rt, v);
                    /* Post/pre-index writeback on single-reg imm9 */
                    if ((insn & 0x3B200400u) == 0x38000400u) {
                        int32_t imm9 = int32_t((insn >> 12) & 0x1FFu);
                        if (imm9 & 0x100) imm9 |= ~0x1FF;
                        set_xreg(ss, rn, uint64_t(int64_t(get_xreg(ss, rn, true)) + imm9), true);
                    }
                    handled = true;
                }
            }
            /* 2. LDAR / STLR */
            else if ((insn & 0x3FBFFC00u) == 0x089FFC00u) {
                unsigned int width = 1u << ((insn >> 30) & 3u);
                bool is_write = ((insn >> 22) & 1u) == 0;
                unsigned int rt = insn & 0x1Fu;
                uint64_t v = is_write ? get_xreg(ss, rt) : 0;
                if (conn->barRw(bar, off, width, is_write, &v) == 0 && !is_write)
                    set_xreg(ss, rt, v);
                handled = true;
            }
            /* 3. GP STP / LDP (W or X, signed/pre/post-index/non-temporal) */
            else if ((insn & 0x3E000000u) == 0x28000000u) {
                bool is_64 = ((insn >> 31) & 1u) != 0;
                bool is_load = ((insn >> 22) & 1u) != 0;
                unsigned int width = is_64 ? 8u : 4u;
                unsigned int rt = insn & 0x1Fu;
                unsigned int rn = (insn >> 5) & 0x1Fu;
                unsigned int rt2 = (insn >> 10) & 0x1Fu;
                unsigned int mode = (insn >> 23) & 3u;
                uint64_t v1 = is_load ? 0 : get_xreg(ss, rt);
                uint64_t v2 = is_load ? 0 : get_xreg(ss, rt2);
                conn->barRw(bar, off, width, !is_load, &v1);
                conn->barRw(bar, off + width, width, !is_load, &v2);
                if (is_load) {
                    set_xreg(ss, rt, v1);
                    set_xreg(ss, rt2, v2);
                }
                if (mode == 1 || mode == 3) {
                    int32_t imm7 = int32_t((insn >> 15) & 0x7Fu);
                    if (imm7 & 0x40) imm7 |= ~0x7F;
                    set_xreg(ss, rn, uint64_t(int64_t(get_xreg(ss, rn, true)) + int64_t(imm7) * width), true);
                }
                handled = true;
            }
            /* 4. SIMD/FP single-register LDR/STR Q (128-bit) or D (64-bit) or S (32-bit) */
            else if ((insn & 0x3F000000u) == 0x3D000000u ||
                     (insn & 0x3F200C00u) == 0x3C000000u ||
                     (insn & 0x3F200400u) == 0x3C000400u ||
                     (insn & 0x3F200C00u) == 0x3C200800u) {
                unsigned int sz_bits = (insn >> 30) & 3u;
                unsigned int opc = (insn >> 22) & 3u;
                bool is_128 = (sz_bits == 0 && (opc >= 2));
                bool is_load = (opc & 1u) != 0;
                unsigned int width = is_128 ? 16u : (1u << sz_bits);
                unsigned int rt = insn & 0x1Fu;
                unsigned int rn = (insn >> 5) & 0x1Fu;
                if (width == 16u) {
                    uint64_t lo = 0, hi = 0;
                    if (!is_load) {
                        std::memcpy(&lo, &ns->__v[rt], 8);
                        std::memcpy(&hi, reinterpret_cast<const uint8_t *>(&ns->__v[rt]) + 8, 8);
                    }
                    conn->barRw(bar, off, 8, !is_load, &lo);
                    conn->barRw(bar, off + 8, 8, !is_load, &hi);
                    if (is_load) {
                        std::memcpy(&ns->__v[rt], &lo, 8);
                        std::memcpy(reinterpret_cast<uint8_t *>(&ns->__v[rt]) + 8, &hi, 8);
                    }
                } else {
                    uint64_t v = 0;
                    if (!is_load) std::memcpy(&v, &ns->__v[rt], width);
                    conn->barRw(bar, off, width, !is_load, &v);
                    if (is_load) {
                        std::memset(&ns->__v[rt], 0, 16);
                        std::memcpy(&ns->__v[rt], &v, width);
                    }
                }
                if ((insn & 0x3F200400u) == 0x3C000400u) {
                    int32_t imm9 = int32_t((insn >> 12) & 0x1FFu);
                    if (imm9 & 0x100) imm9 |= ~0x1FF;
                    set_xreg(ss, rn, uint64_t(int64_t(get_xreg(ss, rn, true)) + imm9), true);
                }
                handled = true;
            }
            /* 5. SIMD/FP STP/LDP Q/D/S (32/16/8 bytes total) */
            else if ((insn & 0x3E000000u) == 0x2C000000u) {
                unsigned int opc = (insn >> 30) & 3u;
                unsigned int width = (opc == 2) ? 16u : ((opc == 1) ? 8u : 4u);
                bool is_load = ((insn >> 22) & 1u) != 0;
                unsigned int rt = insn & 0x1Fu;
                unsigned int rn = (insn >> 5) & 0x1Fu;
                unsigned int rt2 = (insn >> 10) & 0x1Fu;
                unsigned int mode = (insn >> 23) & 3u;
                unsigned int regs[2] = { rt, rt2 };
                for (unsigned int k = 0; k < 2; ++k) {
                    uint64_t cur_off = off + uint64_t(k) * width;
                    if (width == 16u) {
                        uint64_t lo = 0, hi = 0;
                        if (!is_load) {
                            std::memcpy(&lo, &ns->__v[regs[k]], 8);
                            std::memcpy(&hi, reinterpret_cast<const uint8_t *>(&ns->__v[regs[k]]) + 8, 8);
                        }
                        conn->barRw(bar, cur_off, 8, !is_load, &lo);
                        conn->barRw(bar, cur_off + 8, 8, !is_load, &hi);
                        if (is_load) {
                            std::memcpy(&ns->__v[regs[k]], &lo, 8);
                            std::memcpy(reinterpret_cast<uint8_t *>(&ns->__v[regs[k]]) + 8, &hi, 8);
                        }
                    } else {
                        uint64_t v = 0;
                        if (!is_load) std::memcpy(&v, &ns->__v[regs[k]], width);
                        conn->barRw(bar, cur_off, width, !is_load, &v);
                        if (is_load) {
                            std::memset(&ns->__v[regs[k]], 0, 16);
                            std::memcpy(&ns->__v[regs[k]], &v, width);
                        }
                    }
                }
                if (mode == 1 || mode == 3) {
                    int32_t imm7 = int32_t((insn >> 15) & 0x7Fu);
                    if (imm7 & 0x40) imm7 |= ~0x7F;
                    set_xreg(ss, rn, uint64_t(int64_t(get_xreg(ss, rn, true)) + int64_t(imm7) * width), true);
                }
                handled = true;
            }

            if (handled) {
                ss->__pc += 4;
                return;
            }
            fprintf(stderr, "[cinder-hsa] UNHANDLED BAR%u fault insn=0x%08x off=0x%llx\n",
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

void CinderConnection::ensureBarSigHandler() {
#if defined(__aarch64__)
    std::lock_guard<std::mutex> lk(g_bar_regions_lock);
    if (!g_bar_sig_installed) {
        struct sigaction sa{};
        sa.sa_sigaction = bar_fault_handler;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, &g_prev_segv);
        sigaction(SIGBUS, &sa, &g_prev_bus);
        g_bar_sig_installed = true;
    }
#endif
}

} // namespace

hsa_status_t discover(std::vector<std::shared_ptr<Connection>> &connections) {
    if (const auto *fake = std::getenv("MAC_LINUXGPU_FAKE_TRANSPORT"); fake && fake[0] == '1')
        return discover_fake(connections);
    auto conn = std::make_shared<CinderConnection>();
    const auto status = conn->connectAndInit();
    if (status == HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS)
        return HSA_STATUS_SUCCESS; /* no cinderd running -> 0 GPU agents */
    if (status != HSA_STATUS_SUCCESS)
        return status;
    connections.push_back(std::move(conn));
    return HSA_STATUS_SUCCESS;
}

} // namespace mac_hsa
