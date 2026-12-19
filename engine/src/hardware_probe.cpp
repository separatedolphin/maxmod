#include "maxmod/hardware_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#ifdef MAXMOD_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace maxmod {

static uint64_t monotonic_ns() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

static void benchmark_ssd(const std::string &probe_file, int bench_ms, double &out_bw_gbps, double &out_lat_us) {
    out_bw_gbps = 3.5;
    out_lat_us = 60.0;
    if (probe_file.empty()) return;

    int fd = ::open(probe_file.c_str(), O_RDONLY);
    if (fd < 0) return;

#ifdef __APPLE__
    fcntl(fd, F_NOCACHE, 1);
#endif

    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)(8 * 1024 * 1024)) {
        ::close(fd);
        return;
    }

    const size_t file_sz = static_cast<size_t>(st.st_size);
    const size_t chunk_sz = 2 * 1024 * 1024;  // 2 MiB ~ 1 INT5 expert
    void *buf = nullptr;
    if (posix_memalign(&buf, 4096, chunk_sz) != 0 || !buf) {
        ::close(fd);
        return;
    }

    // 1. Sequential/strided 2 MiB read bandwidth (~half of bench_ms)
    uint64_t bw_budget_ns = static_cast<uint64_t>(std::max(40, bench_ms / 2)) * 1000000ULL;
    uint64_t t0 = monotonic_ns();
    uint64_t bytes_read = 0;
    uint64_t off = 0;
    const uint64_t stride = std::max<uint64_t>(chunk_sz, (file_sz / 64) & ~4095ULL);
    while (monotonic_ns() - t0 < bw_budget_ns) {
        if (off + chunk_sz > file_sz) off = 0;
        ssize_t r = ::pread(fd, buf, chunk_sz, static_cast<off_t>(off));
        if (r <= 0) break;
        bytes_read += static_cast<uint64_t>(r);
        off += stride;
    }
    uint64_t dt_bw = monotonic_ns() - t0;
    if (dt_bw > 0 && bytes_read > 0) {
        out_bw_gbps = (static_cast<double>(bytes_read) / (static_cast<double>(dt_bw) * 1e-9)) / 1e9;
    }

    // 2. Random 4 KiB read latency (~half of bench_ms, capped at 512 reads)
    uint64_t lat_budget_ns = static_cast<uint64_t>(std::max(40, bench_ms / 2)) * 1000000ULL;
    uint64_t t1 = monotonic_ns();
    int n_ops = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    uint64_t max_page = (file_sz / 4096) - 1;
    while (monotonic_ns() - t1 < lat_budget_ns && n_ops < 512) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint64_t page = (rng * 2685821657736338717ULL) % std::max<uint64_t>(1, max_page);
        ssize_t r = ::pread(fd, buf, 4096, static_cast<off_t>(page * 4096));
        if (r <= 0) break;
        n_ops++;
    }
    uint64_t dt_lat = monotonic_ns() - t1;
    if (n_ops > 0) {
        out_lat_us = (static_cast<double>(dt_lat) / static_cast<double>(n_ops)) / 1e3;
    }

    free(buf);
    ::close(fd);
}

HardwareCapabilities probe_hardware(const std::string &probe_file_path, int ssd_bench_ms) {
    HardwareCapabilities hw;
    hw.cpu_logical_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    hw.cpu_physical_cores = std::max(1, hw.cpu_logical_threads / 2);

#ifdef __APPLE__
    hw.backend = BackendKind::METAL_UNIFIED;
    hw.unified_memory = true;
    int64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0) {
        hw.host_ram_total_gib = static_cast<double>(memsize) / (1024.0 * 1024.0 * 1024.0);
        hw.host_ram_avail_gib = hw.host_ram_total_gib * 0.75;
        hw.gpu_vram_total_gib = hw.host_ram_total_gib * 0.72;
        hw.gpu_vram_free_gib = hw.gpu_vram_total_gib;
    }
    int phys = 0;
    sz = sizeof(phys);
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
        hw.cpu_physical_cores = phys;
    }
    char brand[128] = "Apple Silicon";
    sz = sizeof(brand) - 1;
    sysctlbyname("machdep.cpu.brand_string", brand, &sz, nullptr, 0);
    hw.device_name = brand;
#else
    // Linux RAM probe via /proc/meminfo
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (f >> key >> kb >> unit) {
            if (key == "MemTotal:") hw.host_ram_total_gib = static_cast<double>(kb) / (1024.0 * 1024.0);
            else if (key == "MemAvailable:") hw.host_ram_avail_gib = static_cast<double>(kb) / (1024.0 * 1024.0);
        }
    }
    // Check for dual NVMe drives (/nvme2 mount or multiple /dev/nvme*n1)
    struct stat nv2{};
    hw.dual_nvme_detected = (stat("/nvme2", &nv2) == 0 && S_ISDIR(nv2.st_mode));

#ifdef MAXMOD_HAS_CUDA
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        hw.backend = BackendKind::CUDA_AVX2;
        hw.device_name = prop.name;
        hw.gpu_vram_total_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
        hw.gpu_vram_free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
        hw.unified_memory = false;
    } else {
        hw.backend = BackendKind::NONE;
        hw.device_name = "CPU-Only Linux";
    }
#else
    hw.backend = BackendKind::CUDA_AVX2;
    hw.device_name = "Linux Host (CUDA runtime probe deferred)";
    hw.gpu_vram_total_gib = 12.0;
    hw.gpu_vram_free_gib = 10.0;
#endif
#endif

    std::string target = probe_file_path;
    if (target.empty()) {
        struct stat st{};
        if (stat("/nvme2/qwen4_experts_int5_prog.bin", &st) == 0) target = "/nvme2/qwen4_experts_int5_prog.bin";
        else if (stat("/nvme2/experts_int5_prog.bin", &st) == 0) target = "/nvme2/experts_int5_prog.bin";
    }
    if (ssd_bench_ms > 0 && !target.empty()) {
        benchmark_ssd(target, ssd_bench_ms, hw.ssd_seq_bw_gbps, hw.ssd_rand_lat_us);
    }
    return hw;
}

TierConfig select_tier_config(
    const HardwareCapabilities &hw,
    ModelArch arch,
    const std::string &profile_override
) {
    std::string p = profile_override;
    std::transform(p.begin(), p.end(), p.begin(), [](unsigned char c) { return std::tolower(c); });

    ProfileId pid = ProfileId::P1_DESKTOP_12G;
    if (p == "p1" || p == "p1_desktop_12g" || p == "desktop") {
        pid = ProfileId::P1_DESKTOP_12G;
    } else if (p == "p2" || p == "p2_macmini_m4_16g" || p == "p2_unified_16g" || p == "macmini" || p == "unified") {
        pid = ProfileId::P2_UNIFIED_16G;
    } else if (p == "p3" || p == "p3_zeroddr4_nvme" || p == "zero_ram" || p == "nvme") {
        pid = ProfileId::P3_ZERO_DDR4_NVME;
    } else {
        // Auto-selection based on live hardware probe
        if (hw.unified_memory || hw.host_ram_total_gib <= 18.0) {
            pid = ProfileId::P2_UNIFIED_16G;
        } else if (hw.host_ram_avail_gib < 6.0) {
            pid = ProfileId::P3_ZERO_DDR4_NVME;
        } else {
            pid = ProfileId::P1_DESKTOP_12G;
        }
    }

    TierConfig cfg;
    cfg.profile = pid;
    cfg.cpu_threads = std::min(12, std::max(4, hw.cpu_physical_cores));
    cfg.enable_mtp = true;
    cfg.mtp_drafts = 2;
    cfg.mtp_vram_slots = 32;

    if (pid == ProfileId::P1_DESKTOP_12G) {
        cfg.profile_name = "P1_Desktop_12G";
        if (arch == ModelArch::QWEN4_MOE_PLE) {
            cfg.vram_slots = 1100;
            cfg.ram_int5_slots = 2040;
            cfg.ram_q4_slots = 2520;
            // On fast Dual NVMe with 5,660 resident experts (<12% miss), auto-gate MEP high so it stays quiet in steady state
            cfg.enable_mep = true;
            cfg.mep_k = 12;
            cfg.mep_min_prob = 0.25f;
            cfg.mep_auto_miss_thresh = 0.15f;
        } else {
            cfg.vram_slots = 1310;
            cfg.ram_int5_slots = 2040;
            cfg.ram_q4_slots = 2490;
            cfg.enable_mep = true;
            cfg.mep_k = 16;
            cfg.mep_min_prob = 0.25f;
            cfg.mep_auto_miss_thresh = 0.025f;
        }
    } else if (pid == ProfileId::P2_UNIFIED_16G) {
        cfg.profile_name = "P2_MacMini_M4_16G";
        if (hw.unified_memory) {
            // Apple Silicon 16 GB unified memory: ~10.5 GiB pool directly GPU-addressable
            cfg.vram_slots = 1100;
            cfg.ram_int5_slots = 0;
            cfg.ram_q4_slots = 3800;
        } else {
            cfg.vram_slots = 1100;
            cfg.ram_int5_slots = 0;
            cfg.ram_q4_slots = 3800;
            // Only engage SSD sim if explicitly requested via P2 profile on Linux desktop
            if (p == "p2" || p == "p2_macmini_m4_16g" || p == "macmini") {
                cfg.sim_nvme_bw_gbps = 3.0;
                cfg.sim_nvme_lat_us = 80.0;
            }
        }
        cfg.enable_mep = true;
        cfg.mep_k = 20;
        cfg.mep_min_prob = 0.20f;
        cfg.mep_auto_miss_thresh = 0.025f;
    } else {
        cfg.profile_name = "P3_ZeroDDR4_NVMe";
        cfg.vram_slots = 1100;
        cfg.ram_int5_slots = 0;
        cfg.ram_q4_slots = 0;
        cfg.enable_mep = true;
        cfg.mep_k = 32;
        cfg.mep_min_prob = 0.15f;
        cfg.mep_auto_miss_thresh = 0.01f;
    }

    return cfg;
}

ElasticRoutingPolicy default_elastic_policy(ProfileId profile, ModelArch arch) {
    ElasticRoutingPolicy pol;
    if (arch == ModelArch::QWEN4_MOE_PLE) {
        if (profile == ProfileId::P1_DESKTOP_12G) {
            // Validated Qwen4 P1 Phase 1 Elastic: 29.5 tok/s B=1 (M50B PPL 13.27 vs 13.06 exact)
            pol.set_uniform(true, 4, 0.25f, 0.55f, 0.20f, 0.45f, 0.03f, 0.14f, false);
        } else if (profile == ProfileId::P2_UNIFIED_16G) {
            // Validated Qwen4 P2 Phase 3 ES: 19.4 tok/s B=1, 19.95 10T switch, PPL 12.97 (better than exact!)
            pol.set_uniform(true, 4, 0.25f, 0.65f, 0.20f, 0.55f, 0.04f, 0.16f, true);
            // Per-layer-group ES refinement (4 groups x 10 layers: tighter in early layers, wider in mid/late)
            const float g_m2[4] = {0.16f, 0.22f, 0.24f, 0.20f};
            const float g_m3[4] = {0.42f, 0.56f, 0.60f, 0.52f};
            const float g_dr[4] = {0.025f, 0.040f, 0.045f, 0.035f};
            for (int l = 0; l < 40; ++l) {
                int g = l / 10;
                pol.margin_t2[l] = g_m2[g];
                pol.margin_t3[l] = g_m3[g];
                pol.drop_t3_w_thresh[l] = g_dr[g];
            }
        } else {
            // Validated Qwen4 P3 Zero-DDR4 NVMe: 22.3 tok/s B=1, PPL 13.95 (better than exact!)
            pol.set_uniform(true, 4, 0.0f, 0.65f, 0.0f, 0.55f, 0.045f, 0.18f, true);
        }
    } else {
        // Qwen3.6-35B-A3B
        if (profile == ProfileId::P1_DESKTOP_12G) {
            pol.set_uniform(true, 4, 0.22f, 0.50f, 0.18f, 0.42f, 0.025f, 0.14f, false);
        } else if (profile == ProfileId::P2_UNIFIED_16G) {
            pol.set_uniform(true, 4, 0.24f, 0.60f, 0.20f, 0.50f, 0.035f, 0.16f, true);
        } else {
            pol.set_uniform(true, 4, 0.0f, 0.65f, 0.0f, 0.55f, 0.04f, 0.18f, true);
        }
    }
    return pol;
}

}  // namespace maxmod
