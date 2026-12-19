#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// libmaxmod_core C ABI (shared across Linux CUDA, macOS Metal, Python CLI/Server)
// ============================================================================

typedef struct {
    int backend_kind;          // 1=CUDA_AVX2, 2=METAL_UNIFIED
    char device_name[128];
    double gpu_vram_total_gib;
    double gpu_vram_free_gib;
    double host_ram_total_gib;
    double host_ram_avail_gib;
    int unified_memory;
    int cpu_physical_cores;
    int cpu_logical_threads;
    double ssd_seq_bw_gbps;
    double ssd_rand_lat_us;
    int dual_nvme_detected;
} mm_hw_caps_t;

typedef struct {
    int profile_id;            // 1=P1, 2=P2, 3=P3
    char profile_name[64];
    int vram_slots;
    int ram_int5_slots;
    int ram_q4_slots;
    int mtp_vram_slots;
    int cpu_threads;
    int enable_mtp;
    int mtp_drafts;
    int enable_mep;
    int mep_k;
    float mep_min_prob;
    float mep_auto_miss_thresh;
    double sim_nvme_bw_gbps;
    double sim_nvme_lat_us;
} mm_tier_cfg_t;

typedef struct {
    uint64_t tokens;
    uint64_t gpu_hits;
    uint64_t ram_int5_hits;
    uint64_t ram_q4_hits;
    uint64_t nvme_misses;
    uint64_t pf_hits;
    uint64_t t2_swaps;
    uint64_t t3_swaps;
    uint64_t t3_drops;
    uint64_t mtp_steps;
    uint64_t mtp_drafts_proposed;
    uint64_t mtp_drafts_accepted;
    double nvme_ms;
    double cpu_ms;
    double ple_ms;
    double mep_ms;
    double mtp_ms;
    double total_ms;
    double ssd_bytes_read;
} mm_telemetry_t;

// Hardware auto-probe + profile selector
void mm_probe_hardware(const char *probe_file_path, int ssd_bench_ms, mm_hw_caps_t *out_caps);
void mm_select_tier_config(const mm_hw_caps_t *caps, int arch, const char *profile_override, mm_tier_cfg_t *out_cfg);

// Validate .mmpack manifest
int mm_validate_mmpack(const char *pack_dir, char *err_buf, int err_buf_len);

// Standalone C++20 Elastic Router & TierManager test/eval handle
void *mm_tier_mgr_create(const char *hot_profile_path, int vram_slots, int ram_int5_slots, int ram_q4_slots);
void mm_tier_mgr_destroy(void *mgr);
int mm_route_elastic_step(
    void *mgr, int layer, const float *logits, int E, int k_select,
    int enabled, int core_k, float b2, float b3, float m2, float m3, float drop_t3,
    int *out_ids, float *out_w, uint64_t *out_swaps_drops3
);

// Standalone PLE Reader handle (for verification & Metal/CPU paths)
void *mm_ple_open(
    const char *part0, const char *part1, int64_t rows_per_shard, int64_t eos_id,
    const int64_t *mult3, const int64_t *off16, const int64_t *voc16, int disable_os_cache
);
void mm_ple_reset(void *ple);
double mm_ple_lookup(void *ple, int token_id, float *out_2048, int disable_ple);
void mm_ple_close(void *ple);

#ifdef __cplusplus
}
#endif
