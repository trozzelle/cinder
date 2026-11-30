/*
 * Cinder Stage 1b.3: transport_cinder.cpp
 *
 * Implements mac_hsa::Connection and mac_hsa::discover() over cinderd's Unix
 * domain socket + lazy SCM_RIGHTS DART slab shm_fds. Drop-in replacement for
 * transport_iokit.cpp — requires zero IOKit/DriverKit calls and keeps SIP ON.
 */

#include "cinder_bar_trap.h"
#include "cinder_wire.h"
#include "host_window.h"
#include "transport.h"
#include "transport_fake.h"
#include "doorbell_gate.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace mac_hsa {
namespace {

constexpr uint64_t kCinderReportedDriverBuild = 267;
constexpr uint64_t kCinderDefaultMaxWindow    = 4ULL << 30;
constexpr size_t   kMaxRpcChunkBytes          = 16ULL << 20;

struct FreeDeleter {
    void operator()(uint8_t *p) const noexcept { std::free(p); }
};
using WireBuf = std::unique_ptr<uint8_t, FreeDeleter>;

hsa_status_t status_from_wire(int32_t wire_err) {
    if (wire_err == 0) return HSA_STATUS_SUCCESS;
    int32_t host = cinder_wire_errno(wire_err, CINDER_ERRNO_WIRE_TO_HOST);
    int e = host < 0 ? -host : host;
    switch (e) {
    case ENOMEM:
    case ENOSPC:
    case EBUSY:
    case EAGAIN: return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    case EINVAL:
    case ENOENT: return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    case EFAULT: return static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_FAULT);
    default:     return HSA_STATUS_ERROR;
    }
}

class CinderConnection final : public Connection {
public:
    CinderConnection() {
        power_.words[amdgpu::power::Version] = amdgpu::power::kVersion;
        power_.words[amdgpu::power::Generation] = 1;
        power_.words[amdgpu::power::Flags] = amdgpu::power::VRAMPreserved;
    }

    ~CinderConnection() override {
        cinder_bar_trap_unregister_ctx(this);
        if (hdp_page_) {
            munmap(hdp_page_, hdp_page_bytes_);
            hdp_page_ = nullptr;
        }
        if (gate_page_) {
            __atomic_store_n(&gate_page_->retired, 1u, __ATOMIC_SEQ_CST);
            __atomic_store_n(&gate_page_->open, 0u, __ATOMIC_SEQ_CST);
        }
        cinder_client_close(cli_);
        cli_ = nullptr;
        window_.clear();
    }

    hsa_status_t connectAndInit() {
        int32_t rc = cinder_client_open(nullptr, &cli_);
        if (rc != 0) {
            if (rc == -CINDER_LX_ENAMETOOLONG || rc == -CINDER_LX_EINVAL)
                return HSA_STATUS_ERROR_INVALID_ARGUMENT;
            if (rc == -CINDER_LX_ENOENT || rc == -CINDER_LX_ECONNREFUSED)
                return HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS;
            return HSA_STATUS_ERROR;
        }

        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_INFO,
                                       nullptr, 0, &info_, sizeof(info_));
        if (r != 0)
            return status_from_wire(r);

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
                if (cinder_client_call(cli_, CINDER_OP_HSA_SET_WINDOW,
                                       &wreq, sizeof(wreq), nullptr, 0) == 0) {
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
        cinder_hsa_mem_usage_resp resp{};
        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_MEM_USAGE,
                                       nullptr, 0, &resp, sizeof(resp));
        if (r != 0)
            return status_from_wire(r);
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
        cinder_hsa_bo_alloc_resp resp{};
        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_BO_ALLOC,
                                       &req, sizeof(req), &resp, sizeof(resp));
        if (r != 0)
            return status_from_wire(r);
        out = { resp.handle, resp.gpu_va, resp.size };
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t freeBuffer(const DeviceBuffer &buf) override {
        if (!buf.handle) return HSA_STATUS_SUCCESS;
        uintptr_t mapped_va = 0;
        uint64_t mapped_sz = 0;
        cinder_bar_trap_unregister(buf.handle, this, &mapped_va, &mapped_sz);
        if (mapped_va && mapped_sz) {
            munmap(reinterpret_cast<void *>(mapped_va), size_t(mapped_sz));
            std::lock_guard<std::mutex> wlk(window_lock_);
            window_.give(uint64_t(mapped_va), mapped_sz);
        }
        cinder_hsa_bo_free_req req{ buf.handle };
        return status_from_wire(cinder_client_call(cli_, CINDER_OP_HSA_BO_FREE,
                                                   &req, sizeof(req), nullptr, 0));
    }

    hsa_status_t readBuffer(const DeviceBuffer &buf, uint64_t offset, void *dst, size_t size) override {
        if (!size) return HSA_STATUS_SUCCESS;
        auto *out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < size) {
            size_t chunk = std::min(size - done, kMaxRpcChunkBytes);
            cinder_hsa_bo_read_req req{ buf.handle, offset + done, chunk };
            int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_BO_READ,
                                           &req, sizeof(req), out + done, uint32_t(chunk));
            if (r != 0)
                return status_from_wire(r);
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
            cinder_rpc_req rpc{};
            rpc.op        = CINDER_OP_HSA_BO_WRITE;
            rpc.part0     = &req;
            rpc.part0_len = sizeof(req);
            rpc.part1     = in + done;
            rpc.part1_len = uint32_t(chunk);
            cinder_rpc_reply rep{};
            int32_t r = cinder_client_call_ex(cli_, &rpc, &rep);
            WireBuf rep_buf(rep.part0);
            if (r != 0 || rep.status != 0)
                return status_from_wire(r ? r : rep.status);
            done += chunk;
        }
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t invalidateCodeCaches() override {
        cinder_hsa_code_sync_req req{ 200000, 0 };
        return status_from_wire(cinder_client_call(cli_, CINDER_OP_HSA_CODE_SYNC,
                                                   &req, sizeof(req), nullptr, 0));
    }

    hsa_status_t allocateSharedBuffer(uint64_t size, SharedBuffer &out) override {
        if (!size) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        cinder_hsa_bo_alloc_req req{ size, 16384, CINDER_HSA_DOMAIN_GTT, 0 };
        cinder_rpc_req rpc{};
        rpc.op        = CINDER_OP_HSA_BO_ALLOC;
        rpc.part0     = &req;
        rpc.part0_len = sizeof(req);
        cinder_rpc_reply rep{};
        int32_t r = cinder_client_call_ex(cli_, &rpc, &rep);
        WireBuf rep_buf(rep.part0);
        if (r != 0 || rep.status != 0 || !rep_buf ||
            rep.payload_len < sizeof(cinder_hsa_bo_alloc_resp)) {
            return status_from_wire(r ? r : (rep.status ? rep.status : -CINDER_LX_EIO));
        }

        cinder_hsa_bo_alloc_resp resp{};
        std::memcpy(&resp, rep_buf.get(), sizeof(resp));
        size_t need = sizeof(resp) + size_t(resp.nextents) * sizeof(cinder_mmap_extent);
        if (rep.payload_len < need || resp.nextents == 0) {
            cinder_hsa_bo_free_req freq{ resp.handle };
            (void)cinder_client_call(cli_, CINDER_OP_HSA_BO_FREE, &freq, sizeof(freq), nullptr, 0);
            return HSA_STATUS_ERROR;
        }

        const auto *ext = reinterpret_cast<const cinder_mmap_extent *>(rep_buf.get() + sizeof(resp));

        {
            std::lock_guard<std::mutex> wlk(window_lock_);
            if (!window_.take(resp.gpu_va, resp.size)) {
                cinder_hsa_bo_free_req freq{ resp.handle };
                (void)cinder_client_call(cli_, CINDER_OP_HSA_BO_FREE, &freq, sizeof(freq), nullptr, 0);
                return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
            }
        }

        void *mapped = nullptr;
        cinder_map_req mreq{};
        mreq.fixed_target = reinterpret_cast<void *>(uintptr_t(resp.gpu_va));
        mreq.length       = resp.size;
        mreq.prot         = PROT_READ | PROT_WRITE;
        mreq.flags        = CINDER_MAP_ROLLBACK_RESTORE_NONE;
        mreq.extents      = ext;
        mreq.nextents     = resp.nextents;
        int32_t mr = cinder_client_map(cli_, &mreq, &mapped);
        rep_buf.reset();

        if (mr != 0) {
            {
                std::lock_guard<std::mutex> wlk(window_lock_);
                window_.give(resp.gpu_va, resp.size);
            }
            cinder_hsa_bo_free_req freq{ resp.handle };
            (void)cinder_client_call(cli_, CINDER_OP_HSA_BO_FREE, &freq, sizeof(freq), nullptr, 0);
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        out.device = { resp.handle, resp.gpu_va, resp.size };
        out.host = mapped;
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
        cinder_hsa_queue_create_resp resp{};
        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_QUEUE_CREATE,
                                       &req, sizeof(req), &resp, sizeof(resp));
        if (r != 0)
            return status_from_wire(r);
        handle = resp.queue_handle;
        active_queues_.fetch_add(1, std::memory_order_acq_rel);
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t kickQueue(uint64_t handle, uint64_t packet) override {
        cinder_hsa_queue_kick_req req{ handle, packet };
        return status_from_wire(cinder_client_call(cli_, CINDER_OP_HSA_QUEUE_KICK,
                                                   &req, sizeof(req), nullptr, 0));
    }

    hsa_status_t serviceQueue(uint64_t handle, uint64_t &inactive) override {
        cinder_hsa_queue_service_req req{ handle };
        cinder_hsa_queue_service_resp resp{};
        cinder_rpc_req rpc{};
        rpc.op        = CINDER_OP_HSA_QUEUE_SERVICE;
        rpc.part0     = &req;
        rpc.part0_len = sizeof(req);
        cinder_rpc_reply rep{};
        rep.part0     = reinterpret_cast<uint8_t *>(&resp);
        rep.part0_cap = sizeof(resp);
        int32_t r = cinder_client_call_ex(cli_, &rpc, &rep);
        if (r != 0) return status_from_wire(r);
        if (rep.payload_len >= sizeof(resp)) {
            inactive = resp.inactive_value;
            if (resp.fault_flags & 1u) {
                std::lock_guard<std::mutex> lk(fault_lock_);
                has_fault_ = true;
                fault_.address = resp.fault_va;
                fault_.reason = (resp.fault_flags >> 1);
            }
        }
        return status_from_wire(rep.status);
    }

    bool memoryFault(MemoryFault &out) override {
        {
            std::lock_guard<std::mutex> lk(fault_lock_);
            if (has_fault_) {
                out = fault_;
                return true;
            }
        }
        cinder_hsa_fault_resp resp{};
        if (cinder_client_call(cli_, CINDER_OP_HSA_FAULT_QUERY,
                               nullptr, 0, &resp, sizeof(resp)) == 0 && resp.faulted) {
            std::lock_guard<std::mutex> lk(fault_lock_);
            has_fault_ = true;
            fault_.address = resp.fault_va;
            fault_.reason = resp.reason_flags;
            out = fault_;
            return true;
        }
        return false;
    }

    hsa_status_t destroyQueue(uint64_t handle) override {
        cinder_hsa_queue_destroy_req req{ handle };
        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_QUEUE_DESTROY,
                                       &req, sizeof(req), nullptr, 0);
        if (r == 0)
            active_queues_.fetch_sub(1, std::memory_order_acq_rel);
        return status_from_wire(r);
    }

    hsa_status_t copyBuffers(const DeviceBuffer &src, uint64_t srcOffset,
                             const DeviceBuffer &dst, uint64_t dstOffset,
                             size_t size) override {
        if (!size) return HSA_STATUS_SUCCESS;
        cinder_hsa_bo_copy_req req{ src.handle, srcOffset, dst.handle, dstOffset, size };
        return status_from_wire(cinder_client_call(cli_, CINDER_OP_HSA_BO_COPY,
                                                   &req, sizeof(req), nullptr, 0));
    }

    uint64_t maxCopyBytes() override {
        return info_.max_copy_bytes ? info_.max_copy_bytes : kWindowedCopyBytes;
    }

    hsa_status_t powerState(PowerSnapshot &out) override {
        out = power_;
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t createSignalEvent(SignalEvent &out, std::string *why) override {
        cinder_hsa_event_create_resp resp{};
        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_EVENT_CREATE,
                                       nullptr, 0, &resp, sizeof(resp));
        if (r != 0) {
            if (why) *why = "cinderd signal event creation failed";
            return status_from_wire(r);
        }
        out = { resp.id, resp.trigger, resp.mailbox_va };
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t destroySignalEvent(uint32_t id) override {
        cinder_hsa_event_id_req req{ id, 0 };
        return status_from_wire(cinder_client_call(cli_, CINDER_OP_HSA_EVENT_DESTROY,
                                                   &req, sizeof(req), nullptr, 0));
    }

    hsa_status_t setSignalEvent(uint32_t id) override {
        cinder_hsa_event_id_req req{ id, 0 };
        return status_from_wire(cinder_client_call(cli_, CINDER_OP_HSA_EVENT_SET,
                                                   &req, sizeof(req), nullptr, 0));
    }

    hsa_status_t waitSignalEvents(const uint32_t *ids, uint32_t count, uint32_t timeoutMs,
                                  EventWaitResult &result) override {
        if (!ids || count == 0 || count > 64) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        cinder_hsa_event_wait_req req{};
        req.count = count;
        req.all = 0;
        req.timeout_ms = timeoutMs ? timeoutMs : 1u;
        std::memcpy(req.ids, ids, count * sizeof(uint32_t));
        cinder_hsa_event_wait_resp resp{};
        cinder_rpc_req rpc{};
        rpc.op        = CINDER_OP_HSA_EVENT_WAIT;
        rpc.flags     = CINDER_FLAG_ASYNC;
        rpc.part0     = &req;
        rpc.part0_len = sizeof(req);
        cinder_rpc_reply rep{};
        rep.part0     = reinterpret_cast<uint8_t *>(&resp);
        rep.part0_cap = sizeof(resp);
        int32_t r = cinder_client_call_ex(cli_, &rpc, &rep);
        if (r != 0 || rep.status != 0 || rep.payload_len < sizeof(resp))
            return status_from_wire(r ? r : (rep.status ? rep.status : -CINDER_LX_EIO));
        if (resp.result == 0) {
            result = EventWaitResult::Fired;
            return HSA_STATUS_SUCCESS;
        }
        if (resp.result == 1) {
            result = EventWaitResult::TimedOut;
            return HSA_STATUS_SUCCESS;
        }
        return HSA_STATUS_ERROR;
    }

    hsa_status_t enableBarWrites(BarWrites &out, std::string *why) override {
        std::lock_guard<std::mutex> lk(bar_lock_);
        if (bar_writes_.gate) {
            out = bar_writes_;
            return HSA_STATUS_SUCCESS;
        }

        cinder_hsa_bar_enable_resp resp{};
        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_BAR_ENABLE,
                                       nullptr, 0, &resp, sizeof(resp));
        if (r != 0) {
            if (why) *why = "cinderd HDP flush query failed";
            return status_from_wire(r);
        }
        if (resp.bytes < sizeof(uint32_t) || resp.bytes > SIZE_MAX ||
            resp.mem_flush > resp.bytes - sizeof(uint32_t) ||
            resp.reg_flush > resp.bytes - sizeof(uint32_t) ||
            resp.bar_offset > UINT64_MAX - resp.bytes) {
            if (why) *why = "cinderd returned invalid HDP flush geometry";
            return HSA_STATUS_ERROR;
        }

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

        if (!cinder_bar_trap_register(uintptr_t(hpage), resp.bytes, 0,
                                      resp.bar, resp.bar_offset, barRwAdapter, this)) {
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
        cinder_hsa_bo_alloc_resp resp{};
        int32_t r = cinder_client_call(cli_, CINDER_OP_HSA_BO_ALLOC,
                                       &req, sizeof(req), &resp, sizeof(resp));
        if (r != 0)
            return status_from_wire(r);
        out = { resp.handle, resp.gpu_va, resp.size };
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t mapBufferForCPU(const DeviceBuffer &buf) override {
        if (!buf.handle || !buf.address || !buf.size)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;

        cinder_hsa_bo_map_cpu_req req{ buf.handle };
        cinder_rpc_req rpc{};
        rpc.op        = CINDER_OP_HSA_BO_MAP_CPU;
        rpc.part0     = &req;
        rpc.part0_len = sizeof(req);
        cinder_rpc_reply rep{};
        int32_t r = cinder_client_call_ex(cli_, &rpc, &rep);
        WireBuf rep_buf(rep.part0);
        if (r != 0 || rep.status != 0 || !rep_buf ||
            rep.payload_len < sizeof(cinder_hsa_bo_map_cpu_resp)) {
            return status_from_wire(r ? r : (rep.status ? rep.status : -CINDER_LX_EIO));
        }

        cinder_hsa_bo_map_cpu_resp resp{};
        std::memcpy(&resp, rep_buf.get(), sizeof(resp));
        if (resp.nextents == 0 ||
            rep.payload_len < sizeof(resp) + size_t(resp.nextents) * sizeof(cinder_mmap_extent)) {
            return HSA_STATUS_ERROR;
        }

        const auto *ext = reinterpret_cast<const cinder_mmap_extent *>(rep_buf.get() + sizeof(resp));

        {
            std::lock_guard<std::mutex> wlk(window_lock_);
            if (!window_.take(buf.address, buf.size)) {
                return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
            }
        }

        void *target = reinterpret_cast<void *>(uintptr_t(buf.address));
        void *p = mmap(target, size_t(buf.size), PROT_NONE,
                       MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
        if (p != target) {
            std::lock_guard<std::mutex> wlk(window_lock_);
            window_.give(buf.address, buf.size);
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }

        uint64_t cur = 0;
        bool ok = true;
        for (uint32_t i = 0; i < resp.nextents; ++i) {
            if (ext[i].backing != CINDER_RANGE_BAR ||
                ext[i].bytes == 0 ||
                ext[i].bytes > buf.size - cur ||
                ext[i].offset > UINT64_MAX - ext[i].bytes) {
                ok = false;
                break;
            }
            if (!cinder_bar_trap_register(uintptr_t(buf.address + cur), ext[i].bytes,
                                          buf.handle, ext[i].slab_or_bar, ext[i].offset,
                                          barRwAdapter, this)) {
                ok = false;
                break;
            }
            cur += ext[i].bytes;
        }
        rep_buf.reset();
        if (!ok || cur != buf.size) {
            cinder_bar_trap_unregister(buf.handle, this, nullptr, nullptr);
            std::lock_guard<std::mutex> wlk(window_lock_);
            window_.give(buf.address, buf.size);
            return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }
        return HSA_STATUS_SUCCESS;
    }

    hsa_status_t barWriteWait(unsigned) override {
        return cinder_client_is_gone(cli_)
            ? static_cast<hsa_status_t>(HSA_STATUS_ERROR_OUT_OF_RESOURCES)
            : HSA_STATUS_SUCCESS;
    }

    int barRw(uint32_t bar, uint64_t offset, uint32_t width, bool is_write, uint64_t *val) {
        return cinder_client_bar_rw(cli_, bar, offset, width, is_write, val);
    }

private:
    static int barRwAdapter(void *ctx, uint32_t bar, uint64_t offset,
                            uint32_t width, bool is_write, uint64_t *val) {
        return static_cast<CinderConnection *>(ctx)->barRw(bar, offset, width, is_write, val);
    }

    cinder_client *cli_ = nullptr;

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
