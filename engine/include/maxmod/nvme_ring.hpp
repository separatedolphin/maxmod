#pragma once

#include "maxmod/mmpack.hpp"
#include "maxmod/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>

namespace maxmod {

// Cross-platform Phase 2 Async NVMe Prefetch Ring.
// - Uses pread() worker pool for non-blocking background Tier-3 expert fetches
// - On macOS (__APPLE__), applies fcntl(fd, F_NOCACHE, 1) to prevent OS page-cache thrashing
// - Supports optional SSD bandwidth/latency simulator (e.g., 3.0 GB/s + 80 us for P2 Mac Mini M4)
class AsyncNvmeRing {
public:
    AsyncNvmeRing();
    ~AsyncNvmeRing();

    bool init(int fd, int n_slots = 256, int n_threads = 4, bool plane_a_only = true, bool disable_os_cache = false);
    void shutdown();

    void set_simulator(double bw_gbps, double lat_us);
    void begin_layer();
    void submit_batch(const int *layers, const int *eids, int count);

    // Returns pointer to prefetched progressive INT5/Plane-A buffer, or nullptr on miss.
    const uint8_t *lookup_or_wait(
        int layer,
        int eid,
        bool need_full_int5,
        bool *out_is_plane_a,
        uint64_t *out_wait_ns
    );

    // Token-bucket bandwidth + latency pacer for foreground reads when simulator is active.
    void pace_foreground(uint64_t bytes, uint64_t t0_ns);

    uint64_t total_bytes_read() const { return total_bytes_read_.load(std::memory_order_relaxed); }

private:
    struct Slot {
        std::atomic<int> state{0};  // 0=empty, 1=queued, 2=ready
        int layer = -1;
        int eid = -1;
        bool is_plane_a = true;
        uint64_t touch = 0;
        uint8_t *buf = nullptr;
    };

    void worker_loop();
    void pace_io(uint64_t bytes, uint64_t t0_ns);

    int fd_ = -1;
    int n_slots_ = 0;
    bool plane_a_only_ = true;
    std::unique_ptr<Slot[]> slots_;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<int> queue_;
    bool stop_ = false;
    uint64_t touch_clock_ = 0;

    std::atomic<double> sim_bw_gbps_{0.0};
    std::atomic<double> sim_lat_us_{0.0};
    std::mutex pace_mu_;
    uint64_t pace_next_ns_ = 0;
    std::atomic<uint64_t> total_bytes_read_{0};
};

// 20.5B Dual-NVMe N-gram PLE Reader (2.08 KB/tok = 16 heads x 130B INT8+FP16).
// Supports snapshot/rollback for MTP-2 speculative decoding!
class PleReader {
public:
    PleReader();
    ~PleReader();

    bool open(const PleMetadata &meta, bool disable_os_cache = false);
    void close();
    void reset();

    struct StateSnapshot {
        int64_t tok_hist[3];
        int seg_len;
    };

    StateSnapshot snapshot() const;
    void restore(const StateSnapshot &snap);

    // Advances n-gram state with token_id and fills out_2048[2048] FP32 embedding.
    // Returns elapsed milliseconds.
    double lookup_token(int token_id, float *out_2048, bool disable_ple = false);

    // Batched lookup for B tokens (advances state B times).
    double lookup_batch(const int *token_ids, int B, float *out_B_2048, bool disable_ple = false);

    bool is_open() const { return fds_[0] >= 0; }
    uint64_t total_bytes_read() const { return total_bytes_read_; }

private:
    PleMetadata meta_;
    int fds_[2] = {-1, -1};
    int64_t tok_hist_[3] = {248044, 248044, 248044};
    int seg_len_ = 0;
    uint64_t total_bytes_read_ = 0;
};

}  // namespace maxmod
