#include "maxmod/c_api.h"
#include "maxmod/elastic_router.hpp"
#include "maxmod/hardware_probe.hpp"
#include "maxmod/mmpack.hpp"
#include "maxmod/nvme_ring.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace maxmod;

extern "C" {

void mm_probe_hardware(const char *probe_file_path, int ssd_bench_ms, mm_hw_caps_t *out_caps) {
    if (!out_caps) return;
    std::memset(out_caps, 0, sizeof(*out_caps));
    auto hw = probe_hardware(probe_file_path ? probe_file_path : "", ssd_bench_ms);
    out_caps->backend_kind = static_cast<int>(hw.backend);
    std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", hw.device_name.c_str());
    out_caps->gpu_vram_total_gib = hw.gpu_vram_total_gib;
    out_caps->gpu_vram_free_gib = hw.gpu_vram_free_gib;
    out_caps->host_ram_total_gib = hw.host_ram_total_gib;
    out_caps->host_ram_avail_gib = hw.host_ram_avail_gib;
    out_caps->unified_memory = hw.unified_memory ? 1 : 0;
    out_caps->cpu_physical_cores = hw.cpu_physical_cores;
    out_caps->cpu_logical_threads = hw.cpu_logical_threads;
    out_caps->ssd_seq_bw_gbps = hw.ssd_seq_bw_gbps;
    out_caps->ssd_rand_lat_us = hw.ssd_rand_lat_us;
    out_caps->dual_nvme_detected = hw.dual_nvme_detected ? 1 : 0;
}

void mm_select_tier_config(const mm_hw_caps_t *caps, int arch, const char *profile_override, mm_tier_cfg_t *out_cfg) {
    if (!caps || !out_cfg) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    HardwareCapabilities hw;
    hw.backend = static_cast<BackendKind>(caps->backend_kind);
    hw.device_name = caps->device_name;
    hw.gpu_vram_total_gib = caps->gpu_vram_total_gib;
    hw.gpu_vram_free_gib = caps->gpu_vram_free_gib;
    hw.host_ram_total_gib = caps->host_ram_total_gib;
    hw.host_ram_avail_gib = caps->host_ram_avail_gib;
    hw.unified_memory = caps->unified_memory != 0;
    hw.cpu_physical_cores = caps->cpu_physical_cores;
    hw.cpu_logical_threads = caps->cpu_logical_threads;
    hw.ssd_seq_bw_gbps = caps->ssd_seq_bw_gbps;
    hw.ssd_rand_lat_us = caps->ssd_rand_lat_us;
    hw.dual_nvme_detected = caps->dual_nvme_detected != 0;

    auto tc = select_tier_config(hw, static_cast<ModelArch>(arch), profile_override ? profile_override : "auto");
    out_cfg->profile_id = static_cast<int>(tc.profile);
    std::snprintf(out_cfg->profile_name, sizeof(out_cfg->profile_name), "%s", tc.profile_name.c_str());
    out_cfg->vram_slots = tc.vram_slots;
    out_cfg->ram_int5_slots = tc.ram_int5_slots;
    out_cfg->ram_q4_slots = tc.ram_q4_slots;
    out_cfg->mtp_vram_slots = tc.mtp_vram_slots;
    out_cfg->cpu_threads = tc.cpu_threads;
    out_cfg->enable_mtp = tc.enable_mtp ? 1 : 0;
    out_cfg->mtp_drafts = tc.mtp_drafts;
    out_cfg->enable_mep = tc.enable_mep ? 1 : 0;
    out_cfg->mep_k = tc.mep_k;
    out_cfg->mep_min_prob = tc.mep_min_prob;
    out_cfg->mep_auto_miss_thresh = tc.mep_auto_miss_thresh;
    out_cfg->sim_nvme_bw_gbps = tc.sim_nvme_bw_gbps;
    out_cfg->sim_nvme_lat_us = tc.sim_nvme_lat_us;
}

int mm_validate_mmpack(const char *pack_dir, char *err_buf, int err_buf_len) {
    MmpackManifest m;
    std::string err;
    bool ok = load_mmpack_manifest(pack_dir ? pack_dir : "", m, err);
    if (!ok && err_buf && err_buf_len > 0) {
        std::snprintf(err_buf, static_cast<size_t>(err_buf_len), "%s", err.c_str());
    }
    return ok ? 0 : -1;
}

void *mm_tier_mgr_create(const char *hot_profile_path, int vram_slots, int ram_int5_slots, int ram_q4_slots) {
    auto *mgr = new TierManager();
    auto pairs = load_hot_profile(hot_profile_path ? hot_profile_path : "");
    mgr->assign_from_hot_profile(pairs, vram_slots, ram_int5_slots, ram_q4_slots);
    return mgr;
}

void mm_tier_mgr_destroy(void *mgr) {
    delete static_cast<TierManager *>(mgr);
}

int mm_route_elastic_step(
    void *mgr, int layer, const float *logits, int E, int k_select,
    int enabled, int core_k, float b2, float b3, float m2, float m3, float drop_t3,
    int *out_ids, float *out_w, uint64_t *out_swaps_drops3
) {
    auto *tm = static_cast<TierManager *>(mgr);
    ElasticRoutingPolicy pol;
    pol.set_uniform(enabled != 0, core_k, b2, b3, m2, m3, drop_t3, 0.14f, false);
    ElasticRouteStats st{};
    int k_act = route_topk_elastic(pol, *tm, layer, logits, E, k_select, out_ids, out_w, &st);
    if (out_swaps_drops3) {
        out_swaps_drops3[0] = st.t2_swaps;
        out_swaps_drops3[1] = st.t3_swaps;
        out_swaps_drops3[2] = st.t3_drops;
    }
    return k_act;
}

void *mm_ple_open(
    const char *part0, const char *part1, int64_t rows_per_shard, int64_t eos_id,
    const int64_t *mult3, const int64_t *off16, const int64_t *voc16, int disable_os_cache
) {
    PleMetadata meta;
    meta.enabled = true;
    meta.part0_path = part0 ? part0 : "";
    meta.part1_path = part1 ? part1 : "";
    meta.rows_per_shard = rows_per_shard;
    meta.eos_token_id = eos_id;
    std::memcpy(meta.layer_multipliers, mult3, 3 * sizeof(int64_t));
    std::memcpy(meta.ngram_heads_offsets, off16, 16 * sizeof(int64_t));
    std::memcpy(meta.ngram_heads_vocab_sizes, voc16, 16 * sizeof(int64_t));
    auto *reader = new PleReader();
    if (!reader->open(meta, disable_os_cache != 0)) {
        delete reader;
        return nullptr;
    }
    return reader;
}

void mm_ple_reset(void *ple) {
    if (ple) static_cast<PleReader *>(ple)->reset();
}

double mm_ple_lookup(void *ple, int token_id, float *out_2048, int disable_ple) {
    if (!ple) return 0.0;
    return static_cast<PleReader *>(ple)->lookup_token(token_id, out_2048, disable_ple != 0);
}

void mm_ple_close(void *ple) {
    delete static_cast<PleReader *>(ple);
}

}  // extern "C"
