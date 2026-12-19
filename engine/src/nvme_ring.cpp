#include "maxmod/nvme_ring.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace maxmod {

namespace {

inline uint64_t now_ns() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace

// ============================================================================
// AsyncNvmeRing
// ============================================================================

AsyncNvmeRing::AsyncNvmeRing() = default;

AsyncNvmeRing::~AsyncNvmeRing() {
    shutdown();
}

bool AsyncNvmeRing::init(int fd, int n_slots, int n_threads, bool plane_a_only, bool disable_os_cache) {
    shutdown();
    if (fd < 0 || n_slots <= 0) return false;
    fd_ = fd;
    n_slots_ = n_slots;
    plane_a_only_ = plane_a_only;
    stop_ = false;

#ifdef __APPLE__
    if (disable_os_cache) {
        fcntl(fd_, F_NOCACHE, 1);
    }
#else
    (void)disable_os_cache;
#endif

    slots_ = std::make_unique<Slot[]>(static_cast<size_t>(n_slots_));
    size_t slot_bytes = plane_a_only_ ? PROG_PLANE_A_BYTES : PROG_INT5_BYTES;
    for (int i = 0; i < n_slots_; ++i) {
        void *p = nullptr;
        if (posix_memalign(&p, 4096, slot_bytes) != 0 || !p) {
            shutdown();
            return false;
        }
        slots_[i].buf = static_cast<uint8_t *>(p);
        slots_[i].state.store(0, std::memory_order_relaxed);
    }

    int nt = std::max(1, std::min(8, n_threads));
    workers_.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        workers_.emplace_back(&AsyncNvmeRing::worker_loop, this);
    }
    return true;
}

void AsyncNvmeRing::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto &th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();
    if (slots_) {
        for (int i = 0; i < n_slots_; ++i) {
            if (slots_[i].buf) {
                free(slots_[i].buf);
                slots_[i].buf = nullptr;
            }
        }
        slots_.reset();
    }
    n_slots_ = 0;
    queue_.clear();
    fd_ = -1;
}

void AsyncNvmeRing::set_simulator(double bw_gbps, double lat_us) {
    sim_bw_gbps_.store(bw_gbps, std::memory_order_relaxed);
    sim_lat_us_.store(lat_us, std::memory_order_relaxed);
}

void AsyncNvmeRing::begin_layer() {
    touch_clock_++;
}

void AsyncNvmeRing::pace_io(uint64_t bytes, uint64_t t0_ns) {
    double bw = sim_bw_gbps_.load(std::memory_order_relaxed);
    double lat = sim_lat_us_.load(std::memory_order_relaxed);
    if (bw <= 0.0 && lat <= 0.0) return;

    uint64_t xfer_ns = (bw > 0.0) ? static_cast<uint64_t>((static_cast<double>(bytes) / (bw * 1e9)) * 1e9) : 0;
    uint64_t lat_ns = static_cast<uint64_t>(lat * 1000.0);
    uint64_t target = 0;
    {
        std::lock_guard<std::mutex> lk(pace_mu_);
        uint64_t start = std::max(t0_ns, pace_next_ns_);
        target = start + xfer_ns + lat_ns;
        pace_next_ns_ = target;
    }
    uint64_t now = now_ns();
    if (target > now) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(target - now));
    }
}

void AsyncNvmeRing::pace_foreground(uint64_t bytes, uint64_t t0_ns) {
    pace_io(bytes, t0_ns);
}

void AsyncNvmeRing::submit_batch(const int *layers, const int *eids, int count) {
    if (fd_ < 0 || count <= 0 || n_slots_ <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < count; ++i) {
        int l = layers[i], e = eids[i];
        bool already = false;
        for (int s = 0; s < n_slots_; ++s) {
            int st = slots_[s].state.load(std::memory_order_acquire);
            if (st != 0 && slots_[s].layer == l && slots_[s].eid == e) {
                slots_[s].touch = ++touch_clock_;
                already = true;
                break;
            }
        }
        if (already) continue;

        // Find LRU or empty slot (never evict currently queued slot)
        int victim = -1;
        uint64_t best_touch = UINT64_MAX;
        for (int s = 0; s < n_slots_; ++s) {
            int st = slots_[s].state.load(std::memory_order_acquire);
            if (st == 0) {
                victim = s;
                break;
            }
            if (st == 2 && slots_[s].touch < best_touch) {
                best_touch = slots_[s].touch;
                victim = s;
            }
        }
        if (victim < 0) continue;

        slots_[victim].layer = l;
        slots_[victim].eid = e;
        slots_[victim].is_plane_a = plane_a_only_;
        slots_[victim].touch = ++touch_clock_;
        slots_[victim].state.store(1, std::memory_order_release);
        queue_.push_back(victim);
    }
    cv_.notify_all();
}

void AsyncNvmeRing::worker_loop() {
    while (true) {
        int s = -1;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            s = queue_.front();
            queue_.erase(queue_.begin());
        }
        Slot &sl = slots_[s];
        size_t len = sl.is_plane_a ? PROG_PLANE_A_BYTES : PROG_INT5_BYTES;
        off_t off = (static_cast<off_t>(sl.layer) * MAX_EXPERTS + sl.eid) * static_cast<off_t>(PROG_INT5_BYTES);
        uint64_t t0 = now_ns();
        ssize_t rd = ::pread(fd_, sl.buf, len, off);
        if (rd == static_cast<ssize_t>(len)) {
            total_bytes_read_.fetch_add(static_cast<uint64_t>(len), std::memory_order_relaxed);
            pace_io(static_cast<uint64_t>(len), t0);
            sl.state.store(2, std::memory_order_release);
        } else {
            sl.state.store(0, std::memory_order_release);
        }
    }
}

const uint8_t *AsyncNvmeRing::lookup_or_wait(
    int layer,
    int eid,
    bool need_full_int5,
    bool *out_is_plane_a,
    uint64_t *out_wait_ns
) {
    if (out_wait_ns) *out_wait_ns = 0;
    for (int s = 0; s < n_slots_; ++s) {
        int st = slots_[s].state.load(std::memory_order_acquire);
        if (st == 0) continue;
        if (slots_[s].layer == layer && slots_[s].eid == eid) {
            if (need_full_int5 && slots_[s].is_plane_a) return nullptr;
            uint64_t t0 = now_ns();
            while (slots_[s].state.load(std::memory_order_acquire) == 1) {
                std::this_thread::yield();
            }
            if (out_wait_ns) *out_wait_ns = now_ns() - t0;
            if (slots_[s].state.load(std::memory_order_acquire) == 2 &&
                slots_[s].layer == layer && slots_[s].eid == eid) {
                slots_[s].touch = ++touch_clock_;
                if (out_is_plane_a) *out_is_plane_a = slots_[s].is_plane_a;
                return slots_[s].buf;
            }
            return nullptr;
        }
    }
    return nullptr;
}

// ============================================================================
// PleReader (20.5B Dual-NVMe N-gram PLE, rollback-safe for MTP-2)
// ============================================================================

PleReader::PleReader() = default;

PleReader::~PleReader() {
    close();
}

bool PleReader::open(const PleMetadata &meta, bool disable_os_cache) {
    close();
    meta_ = meta;
    if (!meta.enabled || meta.part0_path.empty()) return false;
    fds_[0] = ::open(meta.part0_path.c_str(), O_RDONLY);
    if (fds_[0] < 0) return false;
    if (!meta.part1_path.empty()) {
        fds_[1] = ::open(meta.part1_path.c_str(), O_RDONLY);
    }
#ifdef __APPLE__
    if (disable_os_cache) {
        if (fds_[0] >= 0) fcntl(fds_[0], F_NOCACHE, 1);
        if (fds_[1] >= 0) fcntl(fds_[1], F_NOCACHE, 1);
    }
#else
    (void)disable_os_cache;
#endif
    reset();
    return true;
}

void PleReader::close() {
    if (fds_[0] >= 0) { ::close(fds_[0]); fds_[0] = -1; }
    if (fds_[1] >= 0) { ::close(fds_[1]); fds_[1] = -1; }
}

void PleReader::reset() {
    seg_len_ = 0;
    tok_hist_[0] = meta_.eos_token_id;
    tok_hist_[1] = meta_.eos_token_id;
    tok_hist_[2] = meta_.eos_token_id;
}

PleReader::StateSnapshot PleReader::snapshot() const {
    StateSnapshot s;
    std::memcpy(s.tok_hist, tok_hist_, sizeof(tok_hist_));
    s.seg_len = seg_len_;
    return s;
}

void PleReader::restore(const StateSnapshot &snap) {
    std::memcpy(tok_hist_, snap.tok_hist, sizeof(tok_hist_));
    seg_len_ = snap.seg_len;
}

double PleReader::lookup_token(int token_id, float *out_2048, bool disable_ple) {
    uint64_t t0 = now_ns();
    if (token_id == meta_.eos_token_id) {
        seg_len_ = 0;
        tok_hist_[0] = meta_.eos_token_id;
        tok_hist_[1] = meta_.eos_token_id;
        tok_hist_[2] = meta_.eos_token_id;
    } else {
        tok_hist_[0] = tok_hist_[1];
        tok_hist_[1] = tok_hist_[2];
        tok_hist_[2] = token_id;
        seg_len_++;
    }

    if (disable_ple || fds_[0] < 0) {
        std::memset(out_2048, 0, 2048 * sizeof(float));
        return 0.0;
    }

    int64_t s0 = tok_hist_[2];
    int64_t s1 = (seg_len_ >= 2) ? tok_hist_[1] : meta_.eos_token_id;
    int64_t s2 = (seg_len_ >= 3) ? tok_hist_[0] : meta_.eos_token_id;
    int64_t h2 = (s0 * meta_.layer_multipliers[0]) ^ (s1 * meta_.layer_multipliers[1]);
    int64_t h3 = h2 ^ (s2 * meta_.layer_multipliers[2]);

    uint8_t row_buf[PLE_ROW_BYTES];
    for (int head = 0; head < 16; ++head) {
        int64_t hval = (head < 8) ? h2 : h3;
        int64_t v = meta_.ngram_heads_vocab_sizes[head];
        int64_t rem = hval % v;
        if (rem < 0) rem += v;
        int64_t global_row = meta_.ngram_heads_offsets[head] + rem;
        int64_t shard = global_row / meta_.rows_per_shard;
        int64_t local_row = global_row % meta_.rows_per_shard;
        int fd_idx = (shard < 64) ? 0 : 1;
        int64_t shard_in_file = (shard < 64) ? shard : (shard - 64);
        int fd = (fd_idx == 1 && fds_[1] >= 0) ? fds_[1] : fds_[0];
        off_t byte_off = (shard_in_file * meta_.rows_per_shard + local_row) * static_cast<off_t>(PLE_ROW_BYTES);
        if (::pread(fd, row_buf, PLE_ROW_BYTES, byte_off) != static_cast<ssize_t>(PLE_ROW_BYTES)) {
            std::memset(out_2048 + head * 128, 0, 128 * sizeof(float));
            continue;
        }
        total_bytes_read_ += PLE_ROW_BYTES;
        uint16_t sbits;
        std::memcpy(&sbits, row_buf + 128, 2);
        float sc = fp16_bits_to_f32(sbits);
        const int8_t *q = reinterpret_cast<const int8_t *>(row_buf);
        float *dst = out_2048 + head * 128;
        for (int j = 0; j < 128; ++j) dst[j] = static_cast<float>(q[j]) * sc;
    }
    return static_cast<double>(now_ns() - t0) / 1e6;
}

double PleReader::lookup_batch(const int *token_ids, int B, float *out_B_2048, bool disable_ple) {
    double tot_ms = 0.0;
    for (int b = 0; b < B; ++b) {
        tot_ms += lookup_token(token_ids[b], out_B_2048 + static_cast<size_t>(b) * 2048, disable_ple);
    }
    return tot_ms;
}

}  // namespace maxmod
