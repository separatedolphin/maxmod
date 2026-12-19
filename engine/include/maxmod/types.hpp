#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maxmod {

// ============================================================================
// Core Layout Constants (Hardware-Neutral 2-Plane Progressive INT5 / INT4)
// ============================================================================
static constexpr int MAX_LAYERS = 48;
static constexpr int MAX_EXPERTS = 256;
static constexpr int MAX_TOPK = 16;
static constexpr int MAX_BATCH_DECODE = 4;

// 2-Plane Progressive INT5 per expert (gate_up [1024, 2048] + down [2048, 512]):
//   Plane-A (Q4_hi): 1,179,648 (GU) + 589,824 (DN) = 1,769,472 bytes (1.6875 MiB)
//   Plane-B (lo1)  :   262,144 (GU) + 131,072 (DN) =   393,216 bytes (0.3750 MiB)
//   Total INT5     : 2,162,688 bytes (2.0625 MiB, exact multiple of 4096)
static constexpr size_t PROG_GU_HI4_OFF = 0;
static constexpr size_t PROG_DN_HI4_OFF = 1179648;
static constexpr size_t PROG_PLANE_A_BYTES = 1769472;
static constexpr size_t PROG_GU_LO1_OFF = 1769472;
static constexpr size_t PROG_DN_LO1_OFF = 2031616;
static constexpr size_t PROG_INT5_BYTES = 2162688;

// SoA INT5 layout used by CUDA __dp4a VRAM pool
static constexpr size_t SOA_GU_Q4_OFF = 0;
static constexpr size_t SOA_GU_QH_OFF = 1048576;
static constexpr size_t SOA_GU_SC_OFF = 1310720;
static constexpr size_t SOA_DN_Q4_OFF = 1441792;
static constexpr size_t SOA_DN_QH_OFF = 1966080;
static constexpr size_t SOA_DN_SC_OFF = 2097152;
static constexpr size_t SOA_INT5_BYTES = 2162688;

// INT4-g32 layout used by MTP draft experts
static constexpr size_t INT4_GU_Q4_OFF = 0;
static constexpr size_t INT4_GU_SC_OFF = 1048576;
static constexpr size_t INT4_DN_Q4_OFF = 1179648;
static constexpr size_t INT4_DN_SC_OFF = 1703936;
static constexpr size_t INT4_EXP_BYTES = 1769472;

// 20.5B N-gram PLE row size: 128 int8 + 1 fp16 scale = 130 bytes
static constexpr size_t PLE_ROW_BYTES = 130;

// Packed Group-32 4-bit block (18 bytes)
struct __attribute__((packed)) BlockQ4 {
    uint8_t q4[16];
    uint16_t sc;
};
static_assert(sizeof(BlockQ4) == 18, "BlockQ4 must be exactly 18 bytes");

enum class ModelArch : int {
    UNKNOWN = 0,
    QWEN36_MOE = 1,
    QWEN4_MOE_PLE = 2,
};

enum class ProfileId : int {
    AUTO = 0,
    P1_DESKTOP_12G = 1,
    P2_UNIFIED_16G = 2,
    P3_ZERO_DDR4_NVME = 3,
};

enum class BackendKind : int {
    NONE = 0,
    CUDA_AVX2 = 1,
    METAL_UNIFIED = 2,
};

struct HardwareCapabilities {
    BackendKind backend = BackendKind::NONE;
    std::string device_name;
    double gpu_vram_total_gib = 0.0;
    double gpu_vram_free_gib = 0.0;
    double host_ram_total_gib = 0.0;
    double host_ram_avail_gib = 0.0;
    bool unified_memory = false;
    int cpu_physical_cores = 1;
    int cpu_logical_threads = 1;
    double ssd_seq_bw_gbps = 0.0;
    double ssd_rand_lat_us = 0.0;
    bool dual_nvme_detected = false;
};

struct TierConfig {
    ProfileId profile = ProfileId::P1_DESKTOP_12G;
    std::string profile_name;
    int vram_slots = 1100;
    int ram_int5_slots = 2040;
    int ram_q4_slots = 2520;
    int mtp_vram_slots = 32;
    int cpu_threads = 11;
    bool enable_mtp = true;
    int mtp_drafts = 2;
    bool enable_mep = false;
    int mep_k = 16;
    float mep_min_prob = 0.25f;
    float mep_auto_miss_thresh = 0.025f;
    double sim_nvme_bw_gbps = 0.0;
    double sim_nvme_lat_us = 0.0;
};

struct ElasticRoutingPolicy {
    bool enabled = true;
    int core_k = 4;
    float bias_t2[MAX_LAYERS] = {};
    float bias_t3[MAX_LAYERS] = {};
    float margin_t2[MAX_LAYERS] = {};
    float margin_t3[MAX_LAYERS] = {};
    float drop_t3_w_thresh[MAX_LAYERS] = {};
    float cold_q4_thresh = 0.14f;
    bool force_plane_a = false;

    void set_uniform(
        bool en, int ck,
        float b2, float b3, float m2, float m3,
        float drop_t3, float cold_q4, bool force_pa
    ) {
        enabled = en;
        core_k = ck;
        cold_q4_thresh = cold_q4;
        force_plane_a = force_pa;
        for (int l = 0; l < MAX_LAYERS; ++l) {
            bias_t2[l] = b2;
            bias_t3[l] = b3;
            margin_t2[l] = m2;
            margin_t3[l] = m3;
            drop_t3_w_thresh[l] = drop_t3;
        }
    }
};

struct TelemetryStats {
    uint64_t tokens = 0;
    uint64_t gpu_hits = 0;
    uint64_t ram_int5_hits = 0;
    uint64_t ram_q4_hits = 0;
    uint64_t nvme_misses = 0;
    uint64_t pf_hits = 0;
    uint64_t t2_swaps = 0;
    uint64_t t3_swaps = 0;
    uint64_t t3_drops = 0;
    uint64_t mtp_steps = 0;
    uint64_t mtp_drafts_proposed = 0;
    uint64_t mtp_drafts_accepted = 0;
    double nvme_ms = 0.0;
    double cpu_ms = 0.0;
    double ple_ms = 0.0;
    double mep_ms = 0.0;
    double mtp_ms = 0.0;
    double total_ms = 0.0;
    double ssd_bytes_read = 0.0;
};

}  // namespace maxmod
