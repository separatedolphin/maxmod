/*
 * libmaxmod_qwen4_mtp.so:
 *   MaxMod v14 + M2 Native 31-Key Qwen4 MTP-2 Speculative Decode Engine
 *   + Batched B=1..4 Forward + GDN/PLE Rollback + KV/GDN/PLE Prefix Snapshots!
 *   Runs full 55B Qwen4-35B-A3B (34.7B MoE + 20.5B Dual-NVMe PLE + 1.1B MTP) under ~5 GiB VRAM.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CUDA_CHECK(call)                                                                            \
    do {                                                                                            \
        cudaError_t err = (call);                                                                   \
        if (err != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

extern "C" {
void *cpu_moe_pool_create(int n_threads);
void cpu_moe_pool_destroy(void *handle);
void cpu_moe_pool_run_prog(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, const uint8_t *use_q4, int U, int B, const float *x, float *out
);
void cpu_moe_pool_run_q4(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, int U, int B, const float *x, float *out
);
void cpu_moe_pool_pread_batch(
    void *handle, int fd, uint8_t **dsts, const uint64_t *offs, const size_t *lens, int n
);
void cpu_repack_prog_to_soa_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa);
void cpu_repack_prog_hi4_to_soa_q4_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa_q4);
void cpu_repack_soa_to_blockq4(const uint8_t *src_soa, uint8_t *dst_blk);
void cpu_quantize_prog_to_q2(const uint8_t *src_prog, uint8_t *dst_q2);
void cpu_quantize_prog_to_q1(const uint8_t *src_prog, uint8_t *dst_q1);
void *nvme_pf_create(int fd, int n_slots, int n_threads, int plane_a_only);
void nvme_pf_set_sim(void *handle, double bw_gbps, double lat_us);
void nvme_pf_begin_layer(void *handle);
void nvme_pf_submit_batch(void *handle, const int *layers, const int *eids, int n);
const uint8_t *nvme_pf_lookup_or_wait(
    void *handle, int l, int e, int need_full_int5, int *out_is_plane_a, uint64_t *out_wait_ns
);
void nvme_pf_pace_fg(void *handle, uint64_t bytes, uint64_t t0_ns);
void nvme_pf_destroy(void *handle);
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#include "qwen4_mtp_kernels.cuh"

static constexpr size_t Q2_EXP_BYTES = 1179648;  // 1.125 MiB (BlockQ2)
static constexpr size_t Q1_EXP_BYTES = 786432;   // 0.750 MiB (BlockQ1)

/* ============================================================================
 * Engine Structures
 * ============================================================================ */

typedef struct {
    const __nv_bfloat16 *hc_norm;
    const int8_t *down_q;
    const __half *down_s;
    const int8_t *up_q;
    const __half *up_s;
    const __nv_bfloat16 *inj_w;
} hc_ptrs_t;

typedef struct {
    int is_full_attn;
    hc_ptrs_t attn_hc;
    hc_ptrs_t mlp_hc;
    // Linear attn
    const int8_t *la_qkv_q, *la_z_q, *la_out_q;
    const __half *la_qkv_s, *la_z_s, *la_out_s;
    const __nv_bfloat16 *la_a_w, *la_b_w, *la_conv_w;
    const float *la_A_log, *la_dt_bias, *la_norm_w;
    // Full attn
    const int8_t *fa_q_q, *fa_k_q, *fa_v_q, *fa_o_q;
    const __half *fa_q_s, *fa_k_s, *fa_v_s, *fa_o_s;
    const __nv_bfloat16 *fa_q_norm, *fa_k_norm;
    // Shared expert & router
    const int8_t *sh_g_q, *sh_u_q, *sh_d_q;
    const __half *sh_g_s, *sh_u_s, *sh_d_s;
    const __nv_bfloat16 *sh_gate_w, *router_w;
    // Caches + GDN rollback snapshots
    float *conv_state, *rec_state;
    float *snap_conv, *snap_rec;
    float *saved_qkv, *saved_a, *saved_b;
    __nv_bfloat16 *kv_k, *kv_v;
} q4_layer_t;

typedef struct {
    int loaded;
    const __nv_bfloat16 *pre_fc_norm_emb;   // (2048,)
    const __nv_bfloat16 *pre_fc_norm_hid;   // (8192,)
    const int8_t *fc_emb_q, *fc_hid_q;
    const __half *fc_emb_s, *fc_hid_s;
    hc_ptrs_t attn_hc;
    hc_ptrs_t mlp_hc;
    hc_ptrs_t final_mixer;
    const int8_t *fa_q_q, *fa_k_q, *fa_v_q, *fa_o_q;
    const __half *fa_q_s, *fa_k_s, *fa_v_s, *fa_o_s;
    const __nv_bfloat16 *fa_q_norm, *fa_k_norm;
    const int8_t *sh_g_q, *sh_u_q, *sh_d_q;
    const __half *sh_g_s, *sh_u_s, *sh_d_s;
    const __nv_bfloat16 *sh_gate_w, *router_w;
    __nv_bfloat16 *kv_k, *kv_v;
    // Hybrid INT4-g32 expert pool: hot slots in VRAM + all 256 BlockQ4 in host RAM
    uint8_t *vram_pool_q4;
    uint8_t *host_all_q4;
    int n_vram_slots;
    int vram_slot[256];
} q4_mtp_t;

typedef struct {
    int enabled;
    int core_k;
    float bias_t2[40];
    float bias_t3[40];
    float margin_t2[40];
    float margin_t3[40];
    float drop_t3_w_thresh[40];
    float coalesce_margin[40];
    float coalesce_bonus;
    float cold_q4_thresh;
    int force_plane_a;
} tier_routing_cfg_t;

typedef struct {
    __half *d_blob;
    const __half *n1_w, *n2_w;
    const __half *in1_w, *in1_b, *in2_w, *in2_b;
    const __half *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b, *n3_w;
    const __half *out_w, *out_b;
} mep_head_t;

typedef struct {
    int loaded;
    mep_head_t micro, macro;
    float *d_emb_cur, *d_emb_prev;
    float *d_norm1, *d_norm2, *d_h0, *d_h1, *d_h2;
    float *d_logits;
    float *h_logits;
} mep_sidecar_t;

typedef struct {
    int n_layers, D, V, max_seq, pos;
    float eps;

    q4_layer_t layers[48];
    hc_ptrs_t final_mixer;
    const int8_t *lm_head_q;
    const __half *lm_head_s;
    // Optional 32K shortlist draft lm_head
    int short_V;
    const int8_t *short_lm_q;
    const __half *short_lm_s;
    const int *short_ids_gpu;
    float *cos_all_gpu, *sin_all_gpu;

    // Layer 1 PLE weights & state (with rollback snapshots for B<=4)
    const int8_t *ple_key_q, *ple_val_q;
    const __half *ple_key_s, *ple_val_s;
    const __nv_bfloat16 *ple_norm_k, *ple_norm_q, *ple_norm_conv, *ple_conv_w;
    float *ple_conv_ring;
    float *snap_ple_ring[MAX_B];  // snapshot after each b=0..B-1!
    int ple_fds[2];
    int64_t ple_mult[3], ple_offsets[16], ple_vocabs[16];
    int64_t ple_rows_per_shard, ple_eos_id;
    int64_t tok_hist[3];
    int seg_len;

    // Batched B=1..4 scratchpads
    float *d_hi, *d_hi_norm, *d_hc_mid, *d_hc_up, *d_inj;
    float *d_xn, *d_block_out;
    float *d_qkv, *d_qkv_conv, *d_z, *d_a, *d_b, *d_attn_core;
    float *d_fa_q, *d_fa_k, *d_fa_v;
    float *d_sh_h, *d_sh_out, *d_sh_logit;
    float *d_ple_emb, *d_ple_k, *d_ple_kn, *d_ple_qn, *d_ple_val, *d_ple_gv, *d_ple_gvn;
    float *d_logits;
    int *d_argmax;

    // Native Qwen4 MTP-2 state & scratchpads
    q4_mtp_t mtp;
    float *d_hi_last;       // [8192] main model last committed HC state
    float *d_hi_main_prev;  // [MAX_B, 8192] main HC states for deferred MTP catchup
    float *d_mtp_emb_f32;   // [MAX_B, 2048]
    float *d_mtp_enorm;     // [MAX_B, 2048]
    float *d_mtp_hnorm;     // [MAX_B, 8192]
    float *d_mtp_eproj;     // [MAX_B, 2048]
    float *d_mtp_hproj;     // [MAX_B, 8192]
    float *d_mtp_hi;        // [MAX_B, 8192]
    int fix_toks[MAX_B];
    int n_fix;

    // MoE INT5/INT4 + Dense __dp4a GPU scratch (B<=4, U<=32)
    ActQ8Gpu q8_x, q8_h, q8_dense;
    float *d_h_moe;
    float *d_cpu_out;

    float *h_rlogits, *d_mapped_rlogits;
    float *h_xn, *h_cpu_out;
    float *h_ple_emb;
    int *h_argmax;
    __nv_bfloat16 *h_embed_row, *d_embed_row;

    cudaStream_t compute_stream;
    cudaEvent_t router_ready, xn_ready;
    int embed_fd;
    int experts_fd;

    // 3-Tier Pools
    uint8_t *vram_pool;
    int vram_slots;
    int vram_use_q4;
    int vram_slot_of[40][256];

    uint8_t *ram_int5_pool;
    int ram_int5_slots;
    int ram_int5_slot_of[40][256];

    uint8_t *ram_q4hi_pool;
    int ram_q4hi_slots;
    int ram_q4hi_slot_of[40][256];

    uint8_t *ram_q2_pool;
    int ram_q2_slots;
    int ram_q2_slot_of[40][256];

    uint8_t *ram_q1_pool;
    int ram_q1_slots;
    int ram_q1_slot_of[40][256];

    int q2_experts_fd;
    int q1_experts_fd;
    int nvme_quant_mode; // 0=auto INT5/Q4, 1=force Q4, 2=force Q2, 3=force Q1

    uint8_t *nvme_scratch[MAX_U];
    void *cpu_pool;

    tier_routing_cfg_t tier_cfg;          // Decode policy (default)
    tier_routing_cfg_t prefill_tier_cfg;  // Dedicated Prefill policy (batch-coalescing + parallelization)
    int use_separate_prefill_cfg;
    int *d_probe_targets;
    float *d_probe_nll, *h_probe_nll;
    double sim_nvme_bw_gbps;
    double sim_nvme_lat_us;

    mep_sidecar_t mep;
    void *nvme_pf;
    int mep_pf_enabled;
    int mep_pf_k;
    int mep_pf_plane_a_only;
    float mep_pf_min_prob;
    float mep_pf_auto_miss_thresh;
    float mep_miss_ema;
    int mep_prev_tok;

    // Telemetry
    uint64_t stat_tokens;
    uint64_t stat_gpu_hits, stat_ram_int5_hits, stat_ram_q4_hits, stat_nvme_misses, stat_pf_hits;
    uint64_t stat_t2_swaps, stat_t3_swaps, stat_t3_drops;
    uint64_t stat_batch_coalesces, stat_prefill_unique_experts, stat_prefill_assignments;
    uint64_t stat_mtp_steps, stat_mtp_proposed, stat_mtp_accepted;
    double stat_nvme_ms, stat_cpu_ms, stat_ple_ms, stat_mep_ms, stat_mtp_ms, stat_total_ms;
    double stat_ssd_bytes;
} q4_mtp_eng_t;

/* ============================================================================
 * Host Helpers
 * ============================================================================ */

static inline float fp16_bits_to_f32(uint16_t h) {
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
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void ple_advance_state(q4_mtp_eng_t *eng, int token_id) {
    if (token_id == eng->ple_eos_id) {
        eng->seg_len = 0;
        eng->tok_hist[0] = eng->ple_eos_id;
        eng->tok_hist[1] = eng->ple_eos_id;
        eng->tok_hist[2] = eng->ple_eos_id;
    } else {
        eng->tok_hist[0] = eng->tok_hist[1];
        eng->tok_hist[1] = eng->tok_hist[2];
        eng->tok_hist[2] = token_id;
        eng->seg_len++;
    }
}

static double ple_lookup_token_into(q4_mtp_eng_t *eng, int token_id, float *dst_2048, int disable_ple) {
    uint64_t t0 = now_ns();
    ple_advance_state(eng, token_id);
    if (disable_ple || eng->ple_fds[0] < 0) {
        memset(dst_2048, 0, eng->D * sizeof(float));
        return 0.0;
    }

    int64_t s0 = eng->tok_hist[2];
    int64_t s1 = (eng->seg_len >= 2) ? eng->tok_hist[1] : eng->ple_eos_id;
    int64_t s2 = (eng->seg_len >= 3) ? eng->tok_hist[0] : eng->ple_eos_id;
    int64_t h2 = s0 * eng->ple_mult[0] ^ s1 * eng->ple_mult[1];
    int64_t h3 = h2 ^ s2 * eng->ple_mult[2];

    uint8_t row_buf[130];
    for (int head = 0; head < 16; head++) {
        int64_t hval = (head < 8) ? h2 : h3;
        int64_t v = eng->ple_vocabs[head];
        int64_t rem = hval % v;
        if (rem < 0) rem += v;
        int64_t global_row = eng->ple_offsets[head] + rem;
        int64_t shard = global_row / eng->ple_rows_per_shard;
        int64_t local_row = global_row % eng->ple_rows_per_shard;
        int fd_idx = (shard < 64) ? 0 : 1;
        int64_t shard_in_file = (shard < 64) ? shard : (shard - 64);
        off_t byte_off = (shard_in_file * eng->ple_rows_per_shard + local_row) * 130LL;
        if (pread(eng->ple_fds[fd_idx], row_buf, 130, byte_off) != 130) {
            fprintf(stderr, "PLE pread failed\n");
            exit(1);
        }
        eng->stat_ssd_bytes += 130.0;
        uint16_t sbits;
        memcpy(&sbits, row_buf + 128, 2);
        float sc = fp16_bits_to_f32(sbits);
        const int8_t *q = (const int8_t *)row_buf;
        float *dst = dst_2048 + head * 128;
        for (int j = 0; j < 128; j++) dst[j] = (float)q[j] * sc;
    }
    return (double)(now_ns() - t0) / 1e6;
}

static inline void run_hc_mix_batch(
    q4_mtp_eng_t *eng, const hc_ptrs_t *hc, const float *d_hi_in, int B, float *out_B_2048, int compute_inj
) {
    cudaStream_t cs = eng->compute_stream;
    grouped_rms_norm_8192_batch_kernel<<<dim3(4, B), 256, 0, cs>>>(d_hi_in, hc->hc_norm, eng->d_hi_norm, B, eng->eps);
    launch_int8_gemm_b<false>(B, hc->down_q, hc->down_s, eng->d_hi_norm, eng->d_hc_mid, 256, 8192, eng->q8_dense, cs);
    hc_silu_div4_batch_kernel<<<(B * 256 + 255) / 256, 256, 0, cs>>>(eng->d_hc_mid, B * 256);
    launch_int8_gemm_b<false>(B, hc->up_q, hc->up_s, eng->d_hc_mid, eng->d_hc_up, 8192, 256, eng->q8_dense, cs);
    hc_mix_reduce_batch_kernel<<<dim3(2048 / 256, B), 256, 0, cs>>>(eng->d_hc_up, eng->d_hi_norm, out_B_2048, B, 2048);
    if (compute_inj && hc->inj_w) {
        launch_bf16_gemm_b(B, hc->inj_w, eng->d_hi_norm, eng->d_inj, 4, 8192, cs);
    }
}

static inline int expert_tier_of(const q4_mtp_eng_t *eng, int l, int e) {
    if (eng->vram_slot_of[l][e] >= 0) return 0;
    if (eng->ram_int5_slot_of[l][e] >= 0 || eng->ram_q4hi_slot_of[l][e] >= 0 ||
        eng->ram_q2_slot_of[l][e] >= 0 || eng->ram_q1_slot_of[l][e] >= 0) return 1;
    return 2;
}

static void host_topk_softmax(const float *logits, int E, int k_select, int *out_ids, float *out_w) {
    float top_v[16];
    int top_i[16];
    for (int k = 0; k < k_select; k++) { top_v[k] = -1e30f; top_i[k] = -1; }
    for (int i = 0; i < E; i++) {
        float v = logits[i];
        if (v > top_v[k_select - 1]) {
            int p = k_select - 1;
            while (p > 0 && v > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_i[p] = top_i[p - 1]; p--; }
            top_v[p] = v; top_i[p] = i;
        }
    }
    float max_v = top_v[0], sum = 0.0f;
    for (int k = 0; k < k_select; k++) { out_ids[k] = top_i[k]; out_w[k] = expf(top_v[k] - max_v); sum += out_w[k]; }
    float inv = 1.0f / sum;
    for (int k = 0; k < k_select; k++) out_w[k] *= inv;
}

static int host_topk_softmax_tier_aware_cfg(
    q4_mtp_eng_t *eng, const tier_routing_cfg_t *cfg, int l, const float *logits, int E, int k_select,
    const uint8_t *batch_active, const uint8_t *batch_core, int *out_ids, float *out_w
) {
    if (!cfg->enabled) {
        host_topk_softmax(logits, E, k_select, out_ids, out_w);
        return k_select;
    }

    float raw_v[16];
    int raw_i[16];
    for (int k = 0; k < k_select; k++) { raw_v[k] = -1e30f; raw_i[k] = -1; }
    for (int i = 0; i < E; i++) {
        float v = logits[i];
        if (v > raw_v[k_select - 1]) {
            int p = k_select - 1;
            while (p > 0 && v > raw_v[p - 1]) { raw_v[p] = raw_v[p - 1]; raw_i[p] = raw_i[p - 1]; p--; }
            raw_v[p] = v; raw_i[p] = i;
        }
    }

    int core_k = cfg->core_k;
    if (core_k < 0) core_k = 0;
    if (core_k > k_select) core_k = k_select;

    uint8_t picked[256];
    memset(picked, 0, sizeof(picked));
    for (int k = 0; k < core_k; k++) {
        out_ids[k] = raw_i[k];
        picked[raw_i[k]] = 1;
    }

    float b2 = cfg->bias_t2[l], b3 = cfg->bias_t3[l];
    float m2 = cfg->margin_t2[l], m3 = cfg->margin_t3[l];
    float cm = cfg->coalesce_margin[l];
    float cb = cfg->coalesce_bonus;

    for (int k = core_k; k < k_select; k++) {
        int e_orig = raw_i[k];
        if (picked[e_orig]) {
            float bv = -1e30f; int bi = -1;
            for (int c = 0; c < E; c++) if (!picked[c] && logits[c] > bv) { bv = logits[c]; bi = c; }
            e_orig = bi;
        }
        float z_orig = logits[e_orig];
        int t_orig = expert_tier_of(eng, l, e_orig);
        int orig_active = (batch_active && batch_active[e_orig]) ? 1 : 0;
        int best_e = e_orig;

        if (t_orig > 0 || (batch_active && !orig_active && cm > 0.0f && cb > 0.0f)) {
            float pen_orig = (t_orig == 0) ? 0.0f : ((t_orig == 1) ? b2 : b3);
            if (orig_active) pen_orig -= cb;
            float max_m    = (t_orig == 0) ? 0.0f : ((t_orig == 1) ? m2 : m3);
            float best_sc  = z_orig - pen_orig;

            for (int c = 0; c < E; c++) {
                if (picked[c]) continue;
                int tc = expert_tier_of(eng, l, c);
                int c_active = (batch_active && batch_active[c]) ? 1 : 0;
                int can_tier = (t_orig > 0 && tc < t_orig && max_m > 0.0f && ((t_orig == 1) ? b2 : b3) > 0.0f);
                int can_coal = (batch_active && c_active && !orig_active && cm > 0.0f && cb > 0.0f && tc <= t_orig);
                if (!can_tier && !can_coal) continue;

                float zc = logits[c];
                float gap = z_orig - zc;
                float allowed_m = 0.0f;
                if (can_tier && max_m > allowed_m) allowed_m = max_m;
                if (can_coal && cm > allowed_m) allowed_m = cm;
                if (gap > allowed_m) continue;

                float pen_c = (tc == 0) ? 0.0f : ((tc == 1) ? b2 : b3);
                float sc = zc - pen_c + (c_active ? cb : 0.0f);
                if (sc > best_sc) { best_sc = sc; best_e = c; }
            }
            if (best_e != e_orig) {
                if (batch_active && batch_active[best_e]) eng->stat_batch_coalesces++;
                if (t_orig == 2) eng->stat_t3_swaps++;
                else if (t_orig == 1) eng->stat_t2_swaps++;
            }
        }
        out_ids[k] = best_e;
        picked[best_e] = 1;
    }

    float max_v = -1e30f;
    for (int k = 0; k < k_select; k++) if (logits[out_ids[k]] > max_v) max_v = logits[out_ids[k]];
    float sum = 0.0f;
    for (int k = 0; k < k_select; k++) { out_w[k] = expf(logits[out_ids[k]] - max_v); sum += out_w[k]; }
    float inv = 1.0f / sum;
    for (int k = 0; k < k_select; k++) out_w[k] *= inv;

    float d_thr = cfg->drop_t3_w_thresh[l];
    int k_act = k_select;
    if (d_thr > 0.0f) {
        int dst = 0;
        float kept_sum = 0.0f;
        for (int k = 0; k < k_select; k++) {
            int e = out_ids[k];
            // Never drop a Tier-3 expert that another token in the batch already locked as a core expert (it's free!)
            int already_paid = (batch_core && batch_core[e]) ? 1 : 0;
            if (k >= core_k && !already_paid && expert_tier_of(eng, l, e) == 2 && out_w[k] < d_thr) {
                eng->stat_t3_drops++;
                continue;
            }
            out_ids[dst] = e;
            out_w[dst] = out_w[k];
            kept_sum += out_w[dst];
            dst++;
        }
        if (dst > 0 && dst < k_select) {
            float inv2 = 1.0f / kept_sum;
            for (int k = 0; k < dst; k++) out_w[k] *= inv2;
            k_act = dst;
        }
    }
    return k_act;
}

static void bind_mep_head_ptrs(mep_head_t *hd, __half *blob) {
    hd->d_blob = blob;
    const __half *p = blob;
    hd->n1_w = p; p += 2048;
    hd->n2_w = p; p += 2048;
    hd->in1_w = p; p += 512ULL * 2048;
    hd->in1_b = p; p += 512;
    hd->in2_w = p; p += 512ULL * 2048;
    hd->in2_b = p; p += 512;
    hd->ffn1_w = p; p += 1024ULL * 512;
    hd->ffn1_b = p; p += 1024;
    hd->ffn2_w = p; p += 512ULL * 1024;
    hd->ffn2_b = p; p += 512;
    hd->n3_w = p; p += 512;
    hd->out_w = p; p += 10240ULL * 512;
    hd->out_b = p;
}

static void run_mep_micro_prefetch_batch(q4_mtp_eng_t *eng, const int *toks, int B) {
    if (!eng->mep.loaded || !eng->mep_pf_enabled || !eng->nvme_pf || eng->mep_pf_k <= 0) return;
    if (eng->mep_pf_auto_miss_thresh > 0.0f && eng->stat_tokens >= 8 && eng->mep_miss_ema < eng->mep_pf_auto_miss_thresh) {
        return;
    }
    uint64_t t0 = now_ns();
    cudaStream_t cs = eng->compute_stream;
    const mep_head_t *hd = &eng->mep.micro;

    int K = eng->mep_pf_k * (B > 1 ? 2 : 1);
    if (K > 64) K = 64;
    float min_p = eng->mep_pf_min_prob;
    float min_logit = (min_p > 1e-6f && min_p < 0.999999f) ? logf(min_p / (1.0f - min_p)) : -1e30f;

    float best_v[64];
    int best_l[64], best_e[64];
    int n_sel = 0;

    for (int b = 0; b < B; b++) {
        const float *src_emb = eng->d_hi + (size_t)b * 8192;
        CUDA_CHECK(cudaMemcpyAsync(eng->mep.d_emb_cur, src_emb, 2048 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        if (eng->mep_prev_tok < 0) {
            CUDA_CHECK(cudaMemcpyAsync(eng->mep.d_emb_prev, src_emb, 2048 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        }
        mep_rmsnorm_kernel<<<1, 256, 0, cs>>>(eng->mep.d_emb_cur, hd->n1_w, eng->mep.d_norm1, 2048);
        mep_rmsnorm_kernel<<<1, 256, 0, cs>>>(eng->mep.d_emb_prev, hd->n2_w, eng->mep.d_norm2, 2048);
        mep_dual_linear_silu_kernel<<<512 / 4, 128, 0, cs>>>(
            eng->mep.d_norm1, eng->mep.d_norm2, hd->in1_w, hd->in1_b, hd->in2_w, eng->mep.d_h0, 512, 2048
        );
        mep_linear_f16_kernel<1><<<1024 / 4, 128, 0, cs>>>(eng->mep.d_h0, hd->ffn1_w, hd->ffn1_b, eng->mep.d_h1, 1024, 512);
        mep_linear_f16_kernel<2><<<512 / 4, 128, 0, cs>>>(eng->mep.d_h1, hd->ffn2_w, hd->ffn2_b, eng->mep.d_h0, 512, 1024);
        mep_rmsnorm_kernel<<<1, 256, 0, cs>>>(eng->mep.d_h0, hd->n3_w, eng->mep.d_h2, 512);
        mep_linear_f16_kernel<0><<<10240 / 4, 128, 0, cs>>>(eng->mep.d_h2, hd->out_w, hd->out_b, eng->mep.d_logits, 10240, 512);
        CUDA_CHECK(cudaMemcpyAsync(eng->mep.h_logits, eng->mep.d_logits, 10240 * sizeof(float), cudaMemcpyDeviceToHost, cs));
        CUDA_CHECK(cudaMemcpyAsync(eng->mep.d_emb_prev, eng->mep.d_emb_cur, 2048 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        CUDA_CHECK(cudaStreamSynchronize(cs));
        eng->mep_prev_tok = toks[b];

        for (int l = 3; l < eng->n_layers; l++) {
            const float *row = eng->mep.h_logits + l * 256;
            for (int e = 0; e < 256; e++) {
                if (expert_tier_of(eng, l, e) != 2) continue;
                float v = row[e];
                if (v < min_logit) continue;
                int dup = 0;
                for (int i = 0; i < n_sel; i++) {
                    if (best_l[i] == l && best_e[i] == e) {
                        if (v > best_v[i]) best_v[i] = v;
                        dup = 1;
                        break;
                    }
                }
                if (dup) continue;
                if (n_sel < K) {
                    int p = n_sel++;
                    while (p > 0 && v > best_v[p - 1]) {
                        best_v[p] = best_v[p - 1]; best_l[p] = best_l[p - 1]; best_e[p] = best_e[p - 1]; p--;
                    }
                    best_v[p] = v; best_l[p] = l; best_e[p] = e;
                } else if (v > best_v[K - 1]) {
                    int p = K - 1;
                    while (p > 0 && v > best_v[p - 1]) {
                        best_v[p] = best_v[p - 1]; best_l[p] = best_l[p - 1]; best_e[p] = best_e[p - 1]; p--;
                    }
                    best_v[p] = v; best_l[p] = l; best_e[p] = e;
                }
            }
        }
    }
    if (n_sel > 0) {
        for (int i = 1; i < n_sel; i++) {
            int kl = best_l[i], ke = best_e[i];
            float kv = best_v[i];
            int j = i - 1;
            while (j >= 0 && best_l[j] > kl) {
                best_l[j + 1] = best_l[j]; best_e[j + 1] = best_e[j]; best_v[j + 1] = best_v[j]; j--;
            }
            best_l[j + 1] = kl; best_e[j + 1] = ke; best_v[j + 1] = kv;
        }
        nvme_pf_submit_batch(eng->nvme_pf, best_l, best_e, n_sel);
    }
    eng->stat_mep_ms += (double)(now_ns() - t0) / 1e6;
}

static void alloc_act_q8(ActQ8Gpu *a, int n_vecs, int K) {
    int G = K / 32;
    CUDA_CHECK(cudaMalloc(&a->q, (size_t)n_vecs * G * 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&a->sc, (size_t)n_vecs * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&a->sc_2, (size_t)n_vecs * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&a->sum15, (size_t)n_vecs * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&a->sum145, (size_t)n_vecs * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&a->sum8, (size_t)n_vecs * G * sizeof(float)));
}

static void free_act_q8(ActQ8Gpu *a) {
    if (a->q) cudaFree(a->q);
    if (a->sc) cudaFree(a->sc);
    if (a->sc_2) cudaFree(a->sc_2);
    if (a->sum15) cudaFree(a->sum15);
    if (a->sum145) cudaFree(a->sum145);
    if (a->sum8) cudaFree(a->sum8);
}

/* ============================================================================
 * M2: Native 31-Key Qwen4 MTP Forward & GDN Rollback
 * ============================================================================ */

static int run_q4_mtp_forward(
    q4_mtp_eng_t *eng, const int *toks, int B, int pos0, const float *d_seed_hi, int sample_last
) {
    uint64_t t_m0 = now_ns();
    cudaStream_t cs = eng->compute_stream;
    q4_mtp_t *m = &eng->mtp;
    int D = eng->D;

    // 1. Load token embeddings [B, 2048]
    for (int b = 0; b < B; b++) {
        off_t off = (off_t)toks[b] * (off_t)(D * 2);
        if (pread(eng->embed_fd, eng->h_embed_row + (size_t)b * D, D * 2, off) != D * 2) exit(1);
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_row, eng->h_embed_row, (size_t)B * D * 2, cudaMemcpyHostToDevice, cs));
    bf16_to_f32_kernel<<<(B * D + 255) / 256, 256, 0, cs>>>(eng->d_embed_row, eng->d_mtp_emb_f32, B * D);

    // 2. Qwen4 4-stream HC MTP input fusion:
    //    e_proj = fc_embedding(GemmaRMSNorm_2048(embed))
    //    h_proj = fc_hidden(GemmaRMSNorm_8192(seed_hi).view(B*4, 2048))
    //    mtp_hi[b, s, d] = e_proj[b, d] + h_proj[b, s, d]
    gemma_rmsnorm_nd_batch_kernel<<<B, 256, 0, cs>>>(eng->d_mtp_emb_f32, m->pre_fc_norm_emb, eng->d_mtp_enorm, D, eng->eps);
    gemma_rmsnorm_nd_batch_kernel<<<B, 256, 0, cs>>>(d_seed_hi, m->pre_fc_norm_hid, eng->d_mtp_hnorm, 4 * D, eng->eps);
    launch_int8_gemm_b<false>(B, m->fc_emb_q, m->fc_emb_s, eng->d_mtp_enorm, eng->d_mtp_eproj, D, D, eng->q8_dense, cs);
    launch_int8_gemm_b<false>(B * 4, m->fc_hid_q, m->fc_hid_s, eng->d_mtp_hnorm, eng->d_mtp_hproj, D, D, eng->q8_dense, cs);
    mtp_qwen4_add_streams_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_mtp_eproj, eng->d_mtp_hproj, eng->d_mtp_hi, B, D);

    // 3. MTP Layer 0 Attention HC -> Full Attention -> HC Inject
    run_hc_mix_batch(eng, &m->attn_hc, eng->d_mtp_hi, B, eng->d_xn, 1);
    launch_quant_q8(eng->d_xn, B, D, eng->q8_x, cs);
    launch_int8_gemm_dp4a_b<false>(B, m->fa_q_q, m->fa_q_s, eng->q8_x, eng->d_fa_q, 8192, D, cs);
    launch_int8_gemm_dp4a_b<false>(B, m->fa_k_q, m->fa_k_s, eng->q8_x, eng->d_fa_k, 512, D, cs);
    launch_int8_gemm_dp4a_b<false>(B, m->fa_v_q, m->fa_v_s, eng->q8_x, eng->d_fa_v, 512, D, cs);
    for (int b = 0; b < B; b++) {
        int p = pos0 + b;
        const float *cos_p = eng->cos_all_gpu + p * 64;
        const float *sin_p = eng->sin_all_gpu + p * 64;
        update_kv_cache_kernel<<<2, 256, 0, cs>>>(
            eng->d_fa_k + (size_t)b * 512, eng->d_fa_v + (size_t)b * 512,
            m->fa_k_norm, cos_p, sin_p, m->kv_k, m->kv_v, p, eng->max_seq, eng->eps
        );
        full_attn_decode_kernel<<<16, 256, 0, cs>>>(
            eng->d_fa_q + (size_t)b * 8192, m->fa_q_norm, cos_p, sin_p,
            m->kv_k, m->kv_v, eng->d_attn_core + (size_t)b * 4096, p + 1, eng->max_seq, eng->eps
        );
    }
    launch_int8_gemm_b<false>(B, m->fa_o_q, m->fa_o_s, eng->d_attn_core, eng->d_block_out, D, 4096, eng->q8_dense, cs);
    hc_inject_add_batch_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_mtp_hi, eng->d_block_out, eng->d_inj, B, D);

    // 4. MTP Layer 0 MLP HC -> Router + Shared Expert + Hybrid INT4-g32 MoE -> HC Inject
    run_hc_mix_batch(eng, &m->mlp_hc, eng->d_mtp_hi, B, eng->d_xn, 1);
    launch_bf16_gemm_b(B, m->router_w, eng->d_xn, eng->d_mapped_rlogits, 256, D, cs);
    CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));
    CUDA_CHECK(cudaMemcpyAsync(eng->h_xn, eng->d_xn, (size_t)B * D * sizeof(float), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaEventRecord(eng->xn_ready, cs));

    launch_quant_q8(eng->d_xn, B, D, eng->q8_x, cs);
    launch_int8_swiglu_dp4a_b(B, m->sh_g_q, m->sh_g_s, m->sh_u_q, m->sh_u_s, eng->q8_x, eng->d_sh_h, 512, D, cs);
    launch_int8_gemm_b<false>(B, m->sh_d_q, m->sh_d_s, eng->d_sh_h, eng->d_sh_out, D, 512, eng->q8_dense, cs);
    launch_bf16_gemm_b(B, m->sh_gate_w, eng->d_xn, eng->d_sh_logit, 1, D, cs);
    CUDA_CHECK(cudaMemsetAsync(eng->d_block_out, 0, (size_t)B * D * sizeof(float), cs));

    CUDA_CHECK(cudaEventSynchronize(eng->router_ready));

    uint8_t exp_mask[256];
    float exp_w[256][MAX_B];
    memset(exp_mask, 0, sizeof(exp_mask));
    for (int b = 0; b < B; b++) {
        int ids[8]; float wts[8];
        host_topk_softmax(eng->h_rlogits + b * 256, 256, 8, ids, wts);
        for (int k = 0; k < 8; k++) {
            int e = ids[k];
            exp_mask[e] |= (uint8_t)(1u << b);
            exp_w[e][b] = wts[k];
        }
    }

    MoeBatchDesc gpu_desc;
    memset(&gpu_desc, 0, sizeof(gpu_desc));
    gpu_desc.B = B;
    const uint8_t *cpu_ptrs[MAX_U];
    uint8_t cpu_mask[MAX_U];
    float cpu_w[MAX_U * MAX_B];
    memset(cpu_w, 0, sizeof(cpu_w));
    int U_cpu = 0;

    for (int e = 0; e < 256; e++) {
        if (!exp_mask[e]) continue;
        int vs = m->vram_slot[e];
        if (vs >= 0) {
            int u = gpu_desc.U++;
            gpu_desc.ptrs[u] = m->vram_pool_q4 + (size_t)vs * INT4_EXP_BYTES;
            gpu_desc.tok_mask[u] = exp_mask[e];
            for (int b = 0; b < B; b++) gpu_desc.tok_w[u][b] = exp_w[e][b];
        } else {
            int u = U_cpu++;
            cpu_ptrs[u] = m->host_all_q4 + (size_t)e * INT4_EXP_BYTES;
            cpu_mask[u] = exp_mask[e];
            for (int b = 0; b < B; b++) cpu_w[u * MAX_B + b] = exp_w[e][b];
        }
    }

    if (gpu_desc.U > 0) {
        int4_moe_gate_up_dp4a_kernel<<<dim3(128, gpu_desc.U), 128, 0, cs>>>(
            gpu_desc, eng->q8_x.q, eng->q8_x.sc, eng->q8_x.sum8, eng->d_h_moe
        );
        launch_quant_q8(eng->d_h_moe, gpu_desc.U * B, 512, eng->q8_h, cs);
        int4_moe_down_dp4a_kernel<<<256, 128, 0, cs>>>(
            gpu_desc, eng->q8_h.q, eng->q8_h.sc, eng->q8_h.sum8, eng->d_block_out
        );
    }
    if (U_cpu > 0) {
        CUDA_CHECK(cudaEventSynchronize(eng->xn_ready));
        cpu_moe_pool_run_q4(eng->cpu_pool, cpu_ptrs, cpu_mask, cpu_w, U_cpu, B, eng->h_xn, eng->h_cpu_out);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_cpu_out, eng->h_cpu_out, (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice, cs));
        vec_add_inplace_batch_kernel<<<(B * D + 255) / 256, 256, 0, cs>>>(eng->d_block_out, eng->d_cpu_out, B * D);
    }

    gated_add_to_mlp_out_batch_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_block_out, eng->d_sh_out, eng->d_sh_logit, B, D);
    hc_inject_add_batch_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_mtp_hi, eng->d_block_out, eng->d_inj, B, D);

    if (!sample_last) {
        eng->stat_mtp_ms += (double)(now_ns() - t_m0) / 1e6;
        return -1;
    }

    // 5. Final MTP HC mixer on last token (b = B - 1) -> lm_head (or 32K shortlist) -> argmax
    run_hc_mix_batch(eng, &m->final_mixer, eng->d_mtp_hi + (size_t)(B - 1) * 8192, 1, eng->d_xn, 0);
    if (eng->short_V > 0 && eng->short_lm_q) {
        launch_int8_gemm_b<false>(1, eng->short_lm_q, eng->short_lm_s, eng->d_xn, eng->d_logits, eng->short_V, D, eng->q8_dense, cs);
        argmax_batch_mapped_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->short_V, eng->short_ids_gpu, eng->d_argmax);
    } else {
        launch_int8_gemm_b<false>(1, eng->lm_head_q, eng->lm_head_s, eng->d_xn, eng->d_logits, eng->V, D, eng->q8_dense, cs);
        argmax_batch_mapped_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, NULL, eng->d_argmax);
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->stat_mtp_ms += (double)(now_ns() - t_m0) / 1e6;
    return eng->h_argmax[0];
}

static void rollback_gdn_states(q4_mtp_eng_t *eng, int n_keep) {
    cudaStream_t cs = eng->compute_stream;
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (lp->is_full_attn) continue;
        CUDA_CHECK(cudaMemcpyAsync(lp->conv_state, lp->snap_conv, 8192 * 4 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        CUDA_CHECK(cudaMemcpyAsync(lp->rec_state, lp->snap_rec, 32 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        for (int b = 0; b < n_keep; b++) {
            causal_conv1d_silu_kernel<<<8192 / 256, 256, 0, cs>>>(
                lp->conv_state, lp->la_conv_w, lp->saved_qkv + (size_t)b * 8192, eng->d_qkv_conv
            );
            deltanet_step_qwen4_kernel<<<32, 128, 0, cs>>>(
                eng->d_qkv_conv, eng->d_z, lp->saved_a + (size_t)b * 32, lp->saved_b + (size_t)b * 32,
                lp->la_A_log, lp->la_dt_bias, lp->la_norm_w, lp->rec_state, eng->d_attn_core, eng->eps
            );
        }
    }
}

/* ============================================================================
 * Batched Main Model Forward (B = 1..4)
 * ============================================================================ */

static void run_main_forward_batch(
    q4_mtp_eng_t *eng, const int *toks, int B, int pos0,
    int compute_logits, int disable_ple, int save_for_rollback, int is_prefill, int *out_picks
) {
    uint64_t tok_t0 = now_ns();
    cudaStream_t cs = eng->compute_stream;
    int D = eng->D;
    const tier_routing_cfg_t *rcfg = (is_prefill && eng->use_separate_prefill_cfg) ? &eng->prefill_tier_cfg : &eng->tier_cfg;

    for (int b = 0; b < B; b++) {
        if (pread(eng->embed_fd, eng->h_embed_row + (size_t)b * D, D * 2, (off_t)toks[b] * (off_t)(D * 2)) != D * 2) exit(1);
        double ple_ms = ple_lookup_token_into(eng, toks[b], eng->h_ple_emb + (size_t)b * D, disable_ple);
        eng->stat_ple_ms += ple_ms;
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_row, eng->h_embed_row, (size_t)B * D * 2, cudaMemcpyHostToDevice, cs));
    init_hyper_state_batch_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_embed_row, eng->d_hi, B, D);
    if (!disable_ple && eng->ple_fds[0] >= 0) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb, (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice, cs));
    }

    // MEP async prefetch across all B tokens in batch
    run_mep_micro_prefetch_batch(eng, toks, B);

    int tok_nvme_misses = 0;
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (eng->nvme_pf) nvme_pf_begin_layer(eng->nvme_pf);

        if (l == 1 && !disable_ple && eng->ple_fds[0] >= 0) {
            launch_quant_q8(eng->d_ple_emb, B, D, eng->q8_dense, cs);
            launch_int8_gemm_dp4a_b<false>(B, eng->ple_key_q, eng->ple_key_s, eng->q8_dense, eng->d_ple_k, 8192, D, cs);
            launch_int8_gemm_dp4a_b<false>(B, eng->ple_val_q, eng->ple_val_s, eng->q8_dense, eng->d_ple_val, D, D, cs);
            grouped_rms_norm_8192_batch_kernel<<<dim3(4, B), 256, 0, cs>>>(eng->d_ple_k, eng->ple_norm_k, eng->d_ple_kn, B, eng->eps);
            grouped_rms_norm_8192_batch_kernel<<<dim3(4, B), 256, 0, cs>>>(eng->d_hi, eng->ple_norm_q, eng->d_ple_qn, B, eng->eps);
            for (int b = 0; b < B; b++) {
                ple_gate_value_kernel<<<4, 256, 0, cs>>>(
                    eng->d_ple_kn + (size_t)b * 8192, eng->d_ple_qn + (size_t)b * 8192,
                    eng->d_ple_val + (size_t)b * D, eng->d_ple_gv + (size_t)b * 8192
                );
            }
            grouped_rms_norm_8192_batch_kernel<<<dim3(4, B), 256, 0, cs>>>(eng->d_ple_gv, eng->ple_norm_conv, eng->d_ple_gvn, B, eng->eps);
            for (int b = 0; b < B; b++) {
                ple_dilated_conv1d_add_kernel<<<8192 / 256, 256, 0, cs>>>(
                    eng->ple_conv_ring, eng->ple_conv_w,
                    eng->d_ple_gvn + (size_t)b * 8192, eng->d_ple_gv + (size_t)b * 8192,
                    eng->d_hi + (size_t)b * 8192
                );
                if (save_for_rollback) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        eng->snap_ple_ring[b], eng->ple_conv_ring, 8192 * 10 * sizeof(float), cudaMemcpyDeviceToDevice, cs
                    ));
                }
            }
        }

        // A. Attention HC -> Token Mixer -> HC Inject
        run_hc_mix_batch(eng, &lp->attn_hc, eng->d_hi, B, eng->d_xn, 1);
        launch_quant_q8(eng->d_xn, B, D, eng->q8_x, cs);
        if (!lp->is_full_attn) {
            launch_int8_gemm_dp4a_b<false>(B, lp->la_qkv_q, lp->la_qkv_s, eng->q8_x, eng->d_qkv, 8192, D, cs);
            launch_int8_gemm_dp4a_b<false>(B, lp->la_z_q, lp->la_z_s, eng->q8_x, eng->d_z, 4096, D, cs);
            launch_bf16_gemm_b(B, lp->la_a_w, eng->d_xn, eng->d_a, 32, D, cs);
            launch_bf16_gemm_b(B, lp->la_b_w, eng->d_xn, eng->d_b, 32, D, cs);

            if (save_for_rollback) {
                CUDA_CHECK(cudaMemcpyAsync(lp->snap_conv, lp->conv_state, 8192 * 4 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(lp->snap_rec, lp->rec_state, 32 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(lp->saved_qkv, eng->d_qkv, (size_t)B * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(lp->saved_a, eng->d_a, (size_t)B * 32 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
                CUDA_CHECK(cudaMemcpyAsync(lp->saved_b, eng->d_b, (size_t)B * 32 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
            }
            for (int b = 0; b < B; b++) {
                causal_conv1d_silu_kernel<<<8192 / 256, 256, 0, cs>>>(
                    lp->conv_state, lp->la_conv_w, eng->d_qkv + (size_t)b * 8192, eng->d_qkv_conv + (size_t)b * 8192
                );
                deltanet_step_qwen4_kernel<<<32, 128, 0, cs>>>(
                    eng->d_qkv_conv + (size_t)b * 8192, eng->d_z + (size_t)b * 4096,
                    eng->d_a + (size_t)b * 32, eng->d_b + (size_t)b * 32,
                    lp->la_A_log, lp->la_dt_bias, lp->la_norm_w,
                    lp->rec_state, eng->d_attn_core + (size_t)b * 4096, eng->eps
                );
            }
            launch_int8_gemm_b<false>(B, lp->la_out_q, lp->la_out_s, eng->d_attn_core, eng->d_block_out, D, 4096, eng->q8_dense, cs);
        } else {
            launch_int8_gemm_dp4a_b<false>(B, lp->fa_q_q, lp->fa_q_s, eng->q8_x, eng->d_fa_q, 8192, D, cs);
            launch_int8_gemm_dp4a_b<false>(B, lp->fa_k_q, lp->fa_k_s, eng->q8_x, eng->d_fa_k, 512, D, cs);
            launch_int8_gemm_dp4a_b<false>(B, lp->fa_v_q, lp->fa_v_s, eng->q8_x, eng->d_fa_v, 512, D, cs);
            for (int b = 0; b < B; b++) {
                int p = pos0 + b;
                const float *cos_p = eng->cos_all_gpu + p * 64;
                const float *sin_p = eng->sin_all_gpu + p * 64;
                update_kv_cache_kernel<<<2, 256, 0, cs>>>(
                    eng->d_fa_k + (size_t)b * 512, eng->d_fa_v + (size_t)b * 512,
                    lp->fa_k_norm, cos_p, sin_p, lp->kv_k, lp->kv_v, p, eng->max_seq, eng->eps
                );
                full_attn_decode_kernel<<<16, 256, 0, cs>>>(
                    eng->d_fa_q + (size_t)b * 8192, lp->fa_q_norm, cos_p, sin_p,
                    lp->kv_k, lp->kv_v, eng->d_attn_core + (size_t)b * 4096, p + 1, eng->max_seq, eng->eps
                );
            }
            launch_int8_gemm_b<false>(B, lp->fa_o_q, lp->fa_o_s, eng->d_attn_core, eng->d_block_out, D, 4096, eng->q8_dense, cs);
        }
        hc_inject_add_batch_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_hi, eng->d_block_out, eng->d_inj, B, D);

        // B. MLP HC -> Router + Shared Expert + Quantize x
        run_hc_mix_batch(eng, &lp->mlp_hc, eng->d_hi, B, eng->d_xn, 1);
        launch_bf16_gemm_b(B, lp->router_w, eng->d_xn, eng->d_mapped_rlogits, 256, D, cs);
        CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));
        CUDA_CHECK(cudaMemcpyAsync(eng->h_xn, eng->d_xn, (size_t)B * D * sizeof(float), cudaMemcpyDeviceToHost, cs));
        CUDA_CHECK(cudaEventRecord(eng->xn_ready, cs));

        launch_quant_q8(eng->d_xn, B, D, eng->q8_x, cs);
        launch_int8_swiglu_dp4a_b(B, lp->sh_g_q, lp->sh_g_s, lp->sh_u_q, lp->sh_u_s, eng->q8_x, eng->d_sh_h, 512, D, cs);
        launch_int8_gemm_b<false>(B, lp->sh_d_q, lp->sh_d_s, eng->d_sh_h, eng->d_sh_out, D, 512, eng->q8_dense, cs);
        launch_bf16_gemm_b(B, lp->sh_gate_w, eng->d_xn, eng->d_sh_logit, 1, D, cs);
        CUDA_CHECK(cudaMemsetAsync(eng->d_block_out, 0, (size_t)B * D * sizeof(float), cs));

        CUDA_CHECK(cudaEventSynchronize(eng->router_ready));

        // Aggregate unique experts across B tokens (2-pass batch-coalescing when B > 1!)
        uint8_t exp_mask[256];
        uint8_t batch_active[256];
        uint8_t batch_core[256];
        float exp_w[256][MAX_B];
        float exp_max_w[256];
        memset(exp_mask, 0, sizeof(exp_mask));
        memset(batch_active, 0, sizeof(batch_active));
        memset(batch_core, 0, sizeof(batch_core));
        memset(exp_max_w, 0, sizeof(exp_max_w));

        if (B > 1 && rcfg->enabled && rcfg->coalesce_bonus > 0.0f && rcfg->coalesce_margin[l] > 0.0f) {
            // Pass 1: Pre-register all B tokens' locked core_k exact experts so every token's tail can coalesce onto them!
            int ck = rcfg->core_k;
            if (ck < 0) ck = 0;
            if (ck > 8) ck = 8;
            for (int b = 0; b < B; b++) {
                const float *lgb = eng->h_rlogits + b * 256;
                float tv[8]; int ti[8];
                for (int k = 0; k < ck; k++) { tv[k] = -1e30f; ti[k] = -1; }
                for (int e = 0; e < 256; e++) {
                    float v = lgb[e];
                    if (ck > 0 && v > tv[ck - 1]) {
                        int p = ck - 1;
                        while (p > 0 && v > tv[p - 1]) { tv[p] = tv[p - 1]; ti[p] = ti[p - 1]; p--; }
                        tv[p] = v; ti[p] = e;
                    }
                }
                for (int k = 0; k < ck; k++) {
                    if (ti[k] >= 0) { batch_active[ti[k]] = 1; batch_core[ti[k]] = 1; }
                }
            }
        }

        int layer_assignments = 0;
        for (int b = 0; b < B; b++) {
            int cur_ids[8]; float cur_w[8];
            const uint8_t *ba = (B > 1 && rcfg->coalesce_bonus > 0.0f) ? batch_active : NULL;
            const uint8_t *bc = (B > 1 && rcfg->coalesce_bonus > 0.0f) ? batch_core : NULL;
            int k_act = host_topk_softmax_tier_aware_cfg(eng, rcfg, l, eng->h_rlogits + b * 256, 256, 8, ba, bc, cur_ids, cur_w);
            layer_assignments += k_act;
            for (int k = 0; k < k_act; k++) {
                int e = cur_ids[k];
                float w = cur_w[k];
                exp_mask[e] |= (uint8_t)(1u << b);
                batch_active[e] = 1;
                exp_w[e][b] = w;
                if (w > exp_max_w[e]) exp_max_w[e] = w;
            }
        }

        MoeBatchDesc gpu_desc;
        memset(&gpu_desc, 0, sizeof(gpu_desc));
        gpu_desc.B = B;

        const uint8_t *cpu_ptrs[MAX_U];
        uint8_t cpu_mask[MAX_U], cpu_q4[MAX_U];
        float cpu_w[MAX_U * MAX_B];
        memset(cpu_w, 0, sizeof(cpu_w));
        int U_cpu = 0;

        uint8_t *pread_dsts[MAX_U];
        uint64_t pread_offs[MAX_U];
        size_t pread_lens[MAX_U];
        int n_pread = 0;
        uint64_t fg_bytes = 0;

        for (int e = 0; e < 256; e++) {
            if (!exp_mask[e]) continue;
            int pop_b = __builtin_popcount((unsigned)exp_mask[e]);
            int vs = eng->vram_slot_of[l][e];
            if (vs >= 0) {
                int u = gpu_desc.U++;
                gpu_desc.ptrs[u] = eng->vram_pool + (size_t)vs * (eng->vram_use_q4 ? INT4_EXP_BYTES : INT5_EXP_BYTES);
                gpu_desc.tok_mask[u] = exp_mask[e];
                for (int b = 0; b < B; b++) gpu_desc.tok_w[u][b] = exp_w[e][b];
                eng->stat_gpu_hits += (uint64_t)pop_b;
            } else if (eng->ram_int5_slot_of[l][e] >= 0) {
                int rs = eng->ram_int5_slot_of[l][e];
                cpu_ptrs[U_cpu] = eng->ram_int5_pool + (size_t)rs * INT5_EXP_BYTES;
                cpu_mask[U_cpu] = exp_mask[e];
                cpu_q4[U_cpu] = 0;
                for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                U_cpu++;
                eng->stat_ram_int5_hits += (uint64_t)pop_b;
            } else if (eng->ram_q4hi_slot_of[l][e] >= 0) {
                int rs = eng->ram_q4hi_slot_of[l][e];
                cpu_ptrs[U_cpu] = eng->ram_q4hi_pool + (size_t)rs * INT4_EXP_BYTES;
                cpu_mask[U_cpu] = exp_mask[e];
                cpu_q4[U_cpu] = 1;
                for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                U_cpu++;
                eng->stat_ram_q4_hits += (uint64_t)pop_b;
            } else if (eng->ram_q2_slot_of[l][e] >= 0) {
                int rs = eng->ram_q2_slot_of[l][e];
                cpu_ptrs[U_cpu] = eng->ram_q2_pool + (size_t)rs * Q2_EXP_BYTES;
                cpu_mask[U_cpu] = exp_mask[e];
                cpu_q4[U_cpu] = 2;
                for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                U_cpu++;
                eng->stat_ram_q4_hits += (uint64_t)pop_b;
            } else if (eng->ram_q1_slot_of[l][e] >= 0) {
                int rs = eng->ram_q1_slot_of[l][e];
                cpu_ptrs[U_cpu] = eng->ram_q1_pool + (size_t)rs * Q1_EXP_BYTES;
                cpu_mask[U_cpu] = exp_mask[e];
                cpu_q4[U_cpu] = 3;
                for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                U_cpu++;
                eng->stat_ram_q4_hits += (uint64_t)pop_b;
            } else if (eng->nvme_quant_mode == 2 && eng->q2_experts_fd >= 0) {
                size_t len = Q2_EXP_BYTES;
                uint8_t *dst = eng->nvme_scratch[n_pread];
                pread_dsts[n_pread] = dst;
                pread_offs[n_pread] = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)Q2_EXP_BYTES;
                pread_lens[n_pread] = len;
                n_pread++;
                fg_bytes += len;
                eng->stat_ssd_bytes += (double)len;
                cpu_ptrs[U_cpu] = dst;
                cpu_mask[U_cpu] = exp_mask[e];
                cpu_q4[U_cpu] = 2;
                for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                U_cpu++;
                eng->stat_nvme_misses += (uint64_t)pop_b;
                tok_nvme_misses += pop_b;
            } else if (eng->nvme_quant_mode == 3 && eng->q1_experts_fd >= 0) {
                size_t len = Q1_EXP_BYTES;
                uint8_t *dst = eng->nvme_scratch[n_pread];
                pread_dsts[n_pread] = dst;
                pread_offs[n_pread] = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)Q1_EXP_BYTES;
                pread_lens[n_pread] = len;
                n_pread++;
                fg_bytes += len;
                eng->stat_ssd_bytes += (double)len;
                cpu_ptrs[U_cpu] = dst;
                cpu_mask[U_cpu] = exp_mask[e];
                cpu_q4[U_cpu] = 3;
                for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                U_cpu++;
                eng->stat_nvme_misses += (uint64_t)pop_b;
                tok_nvme_misses += pop_b;
            } else {
                int use_q4 = (rcfg->force_plane_a || exp_max_w[e] < rcfg->cold_q4_thresh) ? 1 : 0;
                int pf_is_q4 = 0;
                uint64_t pf_wait_ns = 0;
                const uint8_t *pf_ptr = eng->nvme_pf
                    ? nvme_pf_lookup_or_wait(eng->nvme_pf, l, e, !use_q4, &pf_is_q4, &pf_wait_ns)
                    : NULL;
                if (pf_ptr) {
                    cpu_ptrs[U_cpu] = pf_ptr;
                    cpu_mask[U_cpu] = exp_mask[e];
                    cpu_q4[U_cpu] = (uint8_t)pf_is_q4;
                    for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                    U_cpu++;
                    eng->stat_pf_hits += (uint64_t)pop_b;
                    eng->stat_nvme_ms += (double)pf_wait_ns / 1e6;
                    tok_nvme_misses += pop_b;
                } else {
                    size_t len = use_q4 ? INT4_EXP_BYTES : INT5_EXP_BYTES;
                    uint8_t *dst = eng->nvme_scratch[n_pread];
                    pread_dsts[n_pread] = dst;
                    pread_offs[n_pread] = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)INT5_EXP_BYTES;
                    pread_lens[n_pread] = len;
                    n_pread++;
                    fg_bytes += len;
                    eng->stat_ssd_bytes += (double)len;
                    cpu_ptrs[U_cpu] = dst;
                    cpu_mask[U_cpu] = exp_mask[e];
                    cpu_q4[U_cpu] = (uint8_t)use_q4;
                    for (int b = 0; b < B; b++) cpu_w[U_cpu * MAX_B + b] = exp_w[e][b];
                    U_cpu++;
                    eng->stat_nvme_misses += (uint64_t)pop_b;
                    tok_nvme_misses += pop_b;
                }
            }
        }

        if (is_prefill) {
            eng->stat_prefill_unique_experts += (uint64_t)(gpu_desc.U + U_cpu);
            eng->stat_prefill_assignments += (uint64_t)layer_assignments;
        }

        // Launch GPU VRAM experts immediately (overlaps with CPU/NVMe!)
        if (gpu_desc.U > 0) {
            dim3 g_gu(512 / 4, gpu_desc.U);
            if (eng->vram_use_q4) {
                int4_moe_gate_up_dp4a_kernel<<<g_gu, 128, 0, cs>>>(
                    gpu_desc, eng->q8_x.q, eng->q8_x.sc_2, eng->q8_x.sum145, eng->d_h_moe
                );
                launch_quant_q8(eng->d_h_moe, gpu_desc.U * B, 512, eng->q8_h, cs);
                int4_moe_down_dp4a_kernel<<<2048 / 8, 128, 0, cs>>>(
                    gpu_desc, eng->q8_h.q, eng->q8_h.sc_2, eng->q8_h.sum145, eng->d_block_out
                );
            } else {
                int5_moe_gate_up_dp4a_kernel<<<g_gu, 128, 0, cs>>>(
                    gpu_desc, eng->q8_x.q, eng->q8_x.sc, eng->q8_x.sum15, eng->d_h_moe
                );
                launch_quant_q8(eng->d_h_moe, gpu_desc.U * B, 512, eng->q8_h, cs);
                int5_moe_down_dp4a_kernel<<<2048 / 8, 128, 0, cs>>>(
                    gpu_desc, eng->q8_h.q, eng->q8_h.sc, eng->q8_h.sum15, eng->d_block_out
                );
            }
        }

        if (n_pread > 0) {
            uint64_t nt0 = now_ns();
            int read_fd = eng->experts_fd;
            if (eng->nvme_quant_mode == 2 && eng->q2_experts_fd >= 0) read_fd = eng->q2_experts_fd;
            else if (eng->nvme_quant_mode == 3 && eng->q1_experts_fd >= 0) read_fd = eng->q1_experts_fd;
            cpu_moe_pool_pread_batch(eng->cpu_pool, read_fd, pread_dsts, pread_offs, pread_lens, n_pread);
            if (eng->sim_nvme_bw_gbps > 0.0 && eng->nvme_pf) {
                nvme_pf_pace_fg(eng->nvme_pf, fg_bytes, nt0);
            }
            eng->stat_nvme_ms += (double)(now_ns() - nt0) / 1e6;
        }
        if (U_cpu > 0) {
            CUDA_CHECK(cudaEventSynchronize(eng->xn_ready));
            uint64_t ct0 = now_ns();
            cpu_moe_pool_run_prog(eng->cpu_pool, cpu_ptrs, cpu_mask, cpu_w, cpu_q4, U_cpu, B, eng->h_xn, eng->h_cpu_out);
            eng->stat_cpu_ms += (double)(now_ns() - ct0) / 1e6;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_cpu_out, eng->h_cpu_out, (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice, cs));
            vec_add_inplace_batch_kernel<<<(B * D + 255) / 256, 256, 0, cs>>>(eng->d_block_out, eng->d_cpu_out, B * D);
        }

        gated_add_to_mlp_out_batch_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_block_out, eng->d_sh_out, eng->d_sh_logit, B, D);
        hc_inject_add_batch_kernel<<<dim3(D / 256, B), 256, 0, cs>>>(eng->d_hi, eng->d_block_out, eng->d_inj, B, D);
    }

    float miss_rate = (float)tok_nvme_misses / (320.0f * (float)B);
    eng->mep_miss_ema = 0.85f * eng->mep_miss_ema + 0.15f * miss_rate;

    if (!compute_logits) {
        CUDA_CHECK(cudaStreamSynchronize(cs));
        eng->stat_total_ms += (double)(now_ns() - tok_t0) / 1e6;
        return;
    }

    run_hc_mix_batch(eng, &eng->final_mixer, eng->d_hi, B, eng->d_xn, 0);
    launch_int8_gemm_b<false>(B, eng->lm_head_q, eng->lm_head_s, eng->d_xn, eng->d_logits, eng->V, D, eng->q8_dense, cs);
    argmax_batch_mapped_kernel<<<B, 256, 0, cs>>>(eng->d_logits, eng->V, NULL, eng->d_argmax);
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    if (out_picks) {
        for (int b = 0; b < B; b++) out_picks[b] = eng->h_argmax[b];
    }
    eng->stat_total_ms += (double)(now_ns() - tok_t0) / 1e6;
}

/* ============================================================================
 * Public C API
 * ============================================================================ */

extern "C" {

void *q4_v14_create(
    int n_layers, int D, int V, int max_seq, float eps,
    const char *experts_prog_path, const char *embed_path,
    const char *ple_part0, const char *ple_part1,
    int64_t ple_rows_per_shard, int64_t ple_eos_id,
    const int64_t *ple_mult, const int64_t *ple_offsets, const int64_t *ple_vocabs,
    const void *ple_key_q, const void *ple_key_s, const void *ple_val_q, const void *ple_val_s,
    const void *ple_norm_k, const void *ple_norm_q, const void *ple_norm_conv, const void *ple_conv_w,
    const void *fm_norm, const void *fm_down_q, const void *fm_down_s, const void *fm_up_q, const void *fm_up_s,
    const void *lm_head_q, const void *lm_head_s,
    const void *cos_all_f32, const void *sin_all_f32,
    int vram_slots, int ram_int5_slots, int ram_q4hi_slots, int cpu_threads
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)calloc(1, sizeof(q4_mtp_eng_t));
    eng->n_layers = n_layers; eng->D = D; eng->V = V; eng->max_seq = max_seq; eng->eps = eps;

    eng->ple_rows_per_shard = ple_rows_per_shard;
    eng->ple_eos_id = ple_eos_id;
    memcpy(eng->ple_mult, ple_mult, 3 * sizeof(int64_t));
    memcpy(eng->ple_offsets, ple_offsets, 16 * sizeof(int64_t));
    memcpy(eng->ple_vocabs, ple_vocabs, 16 * sizeof(int64_t));
    eng->ple_key_q = (const int8_t *)ple_key_q; eng->ple_key_s = (const __half *)ple_key_s;
    eng->ple_val_q = (const int8_t *)ple_val_q; eng->ple_val_s = (const __half *)ple_val_s;
    eng->ple_norm_k = (const __nv_bfloat16 *)ple_norm_k; eng->ple_norm_q = (const __nv_bfloat16 *)ple_norm_q;
    eng->ple_norm_conv = (const __nv_bfloat16 *)ple_norm_conv; eng->ple_conv_w = (const __nv_bfloat16 *)ple_conv_w;

    eng->final_mixer.hc_norm = (const __nv_bfloat16 *)fm_norm;
    eng->final_mixer.down_q = (const int8_t *)fm_down_q; eng->final_mixer.down_s = (const __half *)fm_down_s;
    eng->final_mixer.up_q = (const int8_t *)fm_up_q; eng->final_mixer.up_s = (const __half *)fm_up_s;
    eng->final_mixer.inj_w = NULL;

    eng->lm_head_q = (const int8_t *)lm_head_q; eng->lm_head_s = (const __half *)lm_head_s;
    eng->cos_all_gpu = (float *)cos_all_f32; eng->sin_all_gpu = (float *)sin_all_f32;

    eng->experts_fd = open(experts_prog_path, O_RDONLY);
    if (eng->experts_fd < 0) { perror("open experts_prog"); return NULL; }
    eng->embed_fd = open(embed_path, O_RDONLY);
    if (eng->embed_fd < 0) { perror("open embed"); return NULL; }
    eng->ple_fds[0] = (ple_part0 && ple_part0[0]) ? open(ple_part0, O_RDONLY) : -1;
    eng->ple_fds[1] = (ple_part1 && ple_part1[0]) ? open(ple_part1, O_RDONLY) : -1;

    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->compute_stream, cudaStreamNonBlocking));
    cudaFuncSetAttribute(deltanet_step_qwen4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->router_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->xn_ready, cudaEventDisableTiming));

    CUDA_CHECK(cudaMalloc(&eng->d_hi, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hi_norm, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hc_mid, (size_t)MAX_B * 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hc_up, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_inj, (size_t)MAX_B * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_xn, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_block_out, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv_conv, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_z, (size_t)MAX_B * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_a, (size_t)MAX_B * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_b, (size_t)MAX_B * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_attn_core, (size_t)MAX_B * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_q, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_k, (size_t)MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_v, (size_t)MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_h, (size_t)MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_out, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_logit, (size_t)MAX_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_emb, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_k, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_kn, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_qn, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_val, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_gv, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_gvn, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->ple_conv_ring, 8192 * 10 * sizeof(float)));
    for (int b = 0; b < MAX_B; b++) {
        CUDA_CHECK(cudaMalloc(&eng->snap_ple_ring[b], 8192 * 10 * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&eng->d_logits, (size_t)MAX_B * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_argmax, (size_t)MAX_B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_probe_targets, (size_t)MAX_B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_probe_nll, (size_t)MAX_B * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(&eng->h_probe_nll, (size_t)MAX_B * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&eng->d_embed_row, (size_t)MAX_B * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_moe, (size_t)MAX_U * MAX_B * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_cpu_out, (size_t)MAX_B * D * sizeof(float)));

    // MTP scratchpads
    CUDA_CHECK(cudaMalloc(&eng->d_hi_last, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hi_main_prev, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_mtp_emb_f32, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_mtp_enorm, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_mtp_hnorm, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_mtp_eproj, (size_t)MAX_B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_mtp_hproj, (size_t)MAX_B * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_mtp_hi, (size_t)MAX_B * 8192 * sizeof(float)));

    alloc_act_q8(&eng->q8_x, MAX_B, D);
    alloc_act_q8(&eng->q8_h, MAX_U * MAX_B, 512);
    alloc_act_q8(&eng->q8_dense, MAX_B * 4, 8192);

    CUDA_CHECK(cudaHostAlloc(&eng->h_rlogits, (size_t)MAX_B * 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_mapped_rlogits, eng->h_rlogits, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_xn, (size_t)MAX_B * D * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_cpu_out, (size_t)MAX_B * D * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_ple_emb, (size_t)MAX_B * D * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_argmax, (size_t)MAX_B * sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_embed_row, (size_t)MAX_B * D * sizeof(__nv_bfloat16), cudaHostAllocDefault));

    for (int l = 0; l < 40; l++)
        for (int e = 0; e < 256; e++) {
            eng->vram_slot_of[l][e] = -1;
            eng->ram_int5_slot_of[l][e] = -1;
            eng->ram_q4hi_slot_of[l][e] = -1;
            eng->ram_q2_slot_of[l][e] = -1;
            eng->ram_q1_slot_of[l][e] = -1;
        }
    eng->q2_experts_fd = -1;
    eng->q1_experts_fd = -1;
    eng->nvme_quant_mode = 0;

    if (vram_slots < 0) {
        eng->vram_use_q4 = 1;
        eng->vram_slots = -vram_slots;
    } else {
        eng->vram_use_q4 = 0;
        eng->vram_slots = vram_slots;
    }
    if (eng->vram_slots > 0) {
        size_t slot_b = eng->vram_use_q4 ? INT4_EXP_BYTES : INT5_EXP_BYTES;
        CUDA_CHECK(cudaMalloc(&eng->vram_pool, (size_t)eng->vram_slots * slot_b));
    }
    eng->ram_int5_slots = ram_int5_slots;
    if (ram_int5_slots > 0) {
        if (posix_memalign((void **)&eng->ram_int5_pool, 64, (size_t)ram_int5_slots * INT5_EXP_BYTES) != 0) return NULL;
    }
    eng->ram_q4hi_slots = ram_q4hi_slots;
    if (ram_q4hi_slots > 0) {
        if (posix_memalign((void **)&eng->ram_q4hi_pool, 64, (size_t)ram_q4hi_slots * INT4_EXP_BYTES) != 0) return NULL;
    }
    for (int i = 0; i < MAX_U; i++) {
        if (posix_memalign((void **)&eng->nvme_scratch[i], 4096, INT5_EXP_BYTES) != 0) return NULL;
    }
    eng->cpu_pool = cpu_moe_pool_create(cpu_threads > 0 ? cpu_threads : 12);
    eng->nvme_pf = nvme_pf_create(eng->experts_fd, 256, 4, 1);
    eng->mep_prev_tok = -1;
    return eng;
}

void q4_v14_set_layer(
    void *handle, int l, int is_full_attn,
    const void *ah_norm, const void *ah_dq, const void *ah_ds, const void *ah_uq, const void *ah_us, const void *ah_inj,
    const void *mh_norm, const void *mh_dq, const void *mh_ds, const void *mh_uq, const void *mh_us, const void *mh_inj,
    const void *p0, const void *p1, const void *p2, const void *p3,
    const void *p4, const void *p5, const void *p6, const void *p7,
    const void *p8, const void *p9, const void *p10, const void *p11,
    const void *sh_g_q, const void *sh_g_s, const void *sh_u_q, const void *sh_u_s,
    const void *sh_d_q, const void *sh_d_s, const void *sh_gate_w, const void *router_w
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    q4_layer_t *lp = &eng->layers[l];
    lp->is_full_attn = is_full_attn;
    lp->attn_hc = {(const __nv_bfloat16 *)ah_norm, (const int8_t *)ah_dq, (const __half *)ah_ds, (const int8_t *)ah_uq, (const __half *)ah_us, (const __nv_bfloat16 *)ah_inj};
    lp->mlp_hc  = {(const __nv_bfloat16 *)mh_norm, (const int8_t *)mh_dq, (const __half *)mh_ds, (const int8_t *)mh_uq, (const __half *)mh_us, (const __nv_bfloat16 *)mh_inj};
    if (!is_full_attn) {
        lp->la_qkv_q = (const int8_t *)p0; lp->la_qkv_s = (const __half *)p1;
        lp->la_z_q = (const int8_t *)p2; lp->la_z_s = (const __half *)p3;
        lp->la_out_q = (const int8_t *)p4; lp->la_out_s = (const __half *)p5;
        lp->la_a_w = (const __nv_bfloat16 *)p6; lp->la_b_w = (const __nv_bfloat16 *)p7;
        lp->la_conv_w = (const __nv_bfloat16 *)p8; lp->la_A_log = (const float *)p9;
        lp->la_dt_bias = (const float *)p10; lp->la_norm_w = (const float *)p11;
        if (!lp->conv_state) {
            CUDA_CHECK(cudaMalloc(&lp->conv_state, 8192 * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lp->rec_state, 32 * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lp->snap_conv, 8192 * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lp->snap_rec, 32 * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lp->saved_qkv, (size_t)MAX_B * 8192 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lp->saved_a, (size_t)MAX_B * 32 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lp->saved_b, (size_t)MAX_B * 32 * sizeof(float)));
        }
    } else {
        lp->fa_q_q = (const int8_t *)p0; lp->fa_q_s = (const __half *)p1;
        lp->fa_k_q = (const int8_t *)p2; lp->fa_k_s = (const __half *)p3;
        lp->fa_v_q = (const int8_t *)p4; lp->fa_v_s = (const __half *)p5;
        lp->fa_o_q = (const int8_t *)p6; lp->fa_o_s = (const __half *)p7;
        lp->fa_q_norm = (const __nv_bfloat16 *)p8; lp->fa_k_norm = (const __nv_bfloat16 *)p9;
        if (!lp->kv_k) {
            CUDA_CHECK(cudaMalloc(&lp->kv_k, (size_t)2 * eng->max_seq * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&lp->kv_v, (size_t)2 * eng->max_seq * 256 * sizeof(__nv_bfloat16)));
        }
    }
    lp->sh_g_q = (const int8_t *)sh_g_q; lp->sh_g_s = (const __half *)sh_g_s;
    lp->sh_u_q = (const int8_t *)sh_u_q; lp->sh_u_s = (const __half *)sh_u_s;
    lp->sh_d_q = (const int8_t *)sh_d_q; lp->sh_d_s = (const __half *)sh_d_s;
    lp->sh_gate_w = (const __nv_bfloat16 *)sh_gate_w;
    lp->router_w = (const __nv_bfloat16 *)router_w;
}

void q4_v14_set_mtp(
    void *handle,
    const void *pre_fc_norm_emb, const void *pre_fc_norm_hid,
    const void *fc_emb_q, const void *fc_emb_s,
    const void *fc_hid_q, const void *fc_hid_s,
    const void *ah_norm, const void *ah_dq, const void *ah_ds, const void *ah_uq, const void *ah_us, const void *ah_inj,
    const void *mh_norm, const void *mh_dq, const void *mh_ds, const void *mh_uq, const void *mh_us, const void *mh_inj,
    const void *fm_norm, const void *fm_dq, const void *fm_ds, const void *fm_uq, const void *fm_us,
    const void *q_q, const void *q_s, const void *k_q, const void *k_s,
    const void *v_q, const void *v_s, const void *o_q, const void *o_s,
    const void *q_norm, const void *k_norm,
    const void *sh_g_q, const void *sh_g_s, const void *sh_u_q, const void *sh_u_s,
    const void *sh_d_q, const void *sh_d_s, const void *sh_gate_w, const void *router_w,
    const void *experts_int4_host_soa, int mtp_vram_slots
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    q4_mtp_t *m = &eng->mtp;
    m->loaded = 1;
    m->pre_fc_norm_emb = (const __nv_bfloat16 *)pre_fc_norm_emb;
    m->pre_fc_norm_hid = (const __nv_bfloat16 *)pre_fc_norm_hid;
    m->fc_emb_q = (const int8_t *)fc_emb_q; m->fc_emb_s = (const __half *)fc_emb_s;
    m->fc_hid_q = (const int8_t *)fc_hid_q; m->fc_hid_s = (const __half *)fc_hid_s;
    m->attn_hc = {(const __nv_bfloat16 *)ah_norm, (const int8_t *)ah_dq, (const __half *)ah_ds, (const int8_t *)ah_uq, (const __half *)ah_us, (const __nv_bfloat16 *)ah_inj};
    m->mlp_hc  = {(const __nv_bfloat16 *)mh_norm, (const int8_t *)mh_dq, (const __half *)mh_ds, (const int8_t *)mh_uq, (const __half *)mh_us, (const __nv_bfloat16 *)mh_inj};
    m->final_mixer = {(const __nv_bfloat16 *)fm_norm, (const int8_t *)fm_dq, (const __half *)fm_ds, (const int8_t *)fm_uq, (const __half *)fm_us, NULL};
    m->fa_q_q = (const int8_t *)q_q; m->fa_q_s = (const __half *)q_s;
    m->fa_k_q = (const int8_t *)k_q; m->fa_k_s = (const __half *)k_s;
    m->fa_v_q = (const int8_t *)v_q; m->fa_v_s = (const __half *)v_s;
    m->fa_o_q = (const int8_t *)o_q; m->fa_o_s = (const __half *)o_s;
    m->fa_q_norm = (const __nv_bfloat16 *)q_norm; m->fa_k_norm = (const __nv_bfloat16 *)k_norm;
    m->sh_g_q = (const int8_t *)sh_g_q; m->sh_g_s = (const __half *)sh_g_s;
    m->sh_u_q = (const int8_t *)sh_u_q; m->sh_u_s = (const __half *)sh_u_s;
    m->sh_d_q = (const int8_t *)sh_d_q; m->sh_d_s = (const __half *)sh_d_s;
    m->sh_gate_w = (const __nv_bfloat16 *)sh_gate_w;
    m->router_w = (const __nv_bfloat16 *)router_w;

    if (mtp_vram_slots < 0) mtp_vram_slots = 32;
    if (mtp_vram_slots > 256) mtp_vram_slots = 256;
    m->n_vram_slots = mtp_vram_slots;
    for (int e = 0; e < 256; e++) m->vram_slot[e] = -1;

    if (posix_memalign((void **)&m->host_all_q4, 64, 256ULL * INT4_EXP_BYTES) != 0) exit(1);
    const uint8_t *src_all = (const uint8_t *)experts_int4_host_soa;
    for (int e = 0; e < 256; e++) {
        cpu_repack_soa_to_blockq4(src_all + (size_t)e * INT4_EXP_BYTES, m->host_all_q4 + (size_t)e * INT4_EXP_BYTES);
    }
    if (mtp_vram_slots > 0) {
        CUDA_CHECK(cudaMalloc(&m->vram_pool_q4, (size_t)mtp_vram_slots * INT4_EXP_BYTES));
        for (int s = 0; s < mtp_vram_slots; s++) {
            m->vram_slot[s] = s;
            CUDA_CHECK(cudaMemcpy(
                m->vram_pool_q4 + (size_t)s * INT4_EXP_BYTES,
                src_all + (size_t)s * INT4_EXP_BYTES, INT4_EXP_BYTES, cudaMemcpyHostToDevice
            ));
        }
    }
    size_t kv_bytes = 2ULL * (size_t)eng->max_seq * 256ULL * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&m->kv_k, kv_bytes));
    CUDA_CHECK(cudaMalloc(&m->kv_v, kv_bytes));
    CUDA_CHECK(cudaMemset(m->kv_k, 0, kv_bytes));
    CUDA_CHECK(cudaMemset(m->kv_v, 0, kv_bytes));
    fprintf(stderr, "[Qwen4-MTP] Native 31-key MTP head loaded (%d VRAM INT4 slots = %.1f MiB VRAM + BlockQ4 CPU pool)\n",
            mtp_vram_slots, (double)mtp_vram_slots * INT4_EXP_BYTES / (1024.0 * 1024.0));
}

void q4_v14_set_short_draft_lm(void *handle, int short_V, const void *sq, const void *ss, const void *sids) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->short_V = short_V;
    eng->short_lm_q = (const int8_t *)sq;
    eng->short_lm_s = (const __half *)ss;
    eng->short_ids_gpu = (const int *)sids;
}

void q4_v14_load_tiers(
    void *handle,
    const int *vram_l, const int *vram_e, int n_vram,
    const int *ram5_l, const int *ram5_e, int n_ram5,
    const int *ram4_l, const int *ram4_e, int n_ram4
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    for (int l = 0; l < 40; l++)
        for (int e = 0; e < 256; e++) {
            eng->vram_slot_of[l][e] = -1;
            eng->ram_int5_slot_of[l][e] = -1;
            eng->ram_q4hi_slot_of[l][e] = -1;
            eng->ram_q2_slot_of[l][e] = -1;
            eng->ram_q1_slot_of[l][e] = -1;
        }
    eng->q2_experts_fd = -1;
    eng->q1_experts_fd = -1;
    eng->nvme_quant_mode = 0;
    uint8_t *tmp_prog = NULL, *tmp_soa = NULL;
    if (posix_memalign((void **)&tmp_prog, 4096, INT5_EXP_BYTES) != 0) exit(1);
    if (posix_memalign((void **)&tmp_soa, 4096, INT5_EXP_BYTES) != 0) exit(1);

    int nv = (n_vram < eng->vram_slots) ? n_vram : eng->vram_slots;
    for (int i = 0; i < nv; i++) {
        int l = vram_l[i], e = vram_e[i];
        off_t off = ((off_t)l * 256 + e) * (off_t)INT5_EXP_BYTES;
        if (eng->vram_use_q4) {
            if (pread(eng->experts_fd, tmp_prog, INT4_EXP_BYTES, off) != (ssize_t)INT4_EXP_BYTES) exit(1);
            cpu_repack_prog_hi4_to_soa_q4_parallel(eng->cpu_pool, tmp_prog, tmp_soa);
            CUDA_CHECK(cudaMemcpy(eng->vram_pool + (size_t)i * INT4_EXP_BYTES, tmp_soa, INT4_EXP_BYTES, cudaMemcpyHostToDevice));
        } else {
            if (pread(eng->experts_fd, tmp_prog, INT5_EXP_BYTES, off) != (ssize_t)INT5_EXP_BYTES) exit(1);
            cpu_repack_prog_to_soa_parallel(eng->cpu_pool, tmp_prog, tmp_soa);
            CUDA_CHECK(cudaMemcpy(eng->vram_pool + (size_t)i * INT5_EXP_BYTES, tmp_soa, INT5_EXP_BYTES, cudaMemcpyHostToDevice));
        }
        eng->vram_slot_of[l][e] = i;
    }
    int n5 = (n_ram5 < eng->ram_int5_slots) ? n_ram5 : eng->ram_int5_slots;
    for (int i = 0; i < n5; i++) {
        int l = ram5_l[i], e = ram5_e[i];
        off_t off = ((off_t)l * 256 + e) * (off_t)INT5_EXP_BYTES;
        if (pread(eng->experts_fd, eng->ram_int5_pool + (size_t)i * INT5_EXP_BYTES, INT5_EXP_BYTES, off) != (ssize_t)INT5_EXP_BYTES) exit(1);
        eng->ram_int5_slot_of[l][e] = i;
    }
    int n4 = (n_ram4 < eng->ram_q4hi_slots) ? n_ram4 : eng->ram_q4hi_slots;
    for (int i = 0; i < n4; i++) {
        int l = ram4_l[i], e = ram4_e[i];
        off_t off = ((off_t)l * 256 + e) * (off_t)INT5_EXP_BYTES;
        if (pread(eng->experts_fd, eng->ram_q4hi_pool + (size_t)i * INT4_EXP_BYTES, INT4_EXP_BYTES, off) != (ssize_t)INT4_EXP_BYTES) exit(1);
        eng->ram_q4hi_slot_of[l][e] = i;
    }
    free(tmp_prog);
    free(tmp_soa);
}

void q4_v14_setup_lowbit_pools(
    void *handle, int ram_q2_slots, int ram_q1_slots,
    const char *q2_bin_path, const char *q1_bin_path
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    if (eng->ram_q2_pool) { free(eng->ram_q2_pool); eng->ram_q2_pool = NULL; }
    if (eng->ram_q1_pool) { free(eng->ram_q1_pool); eng->ram_q1_pool = NULL; }
    if (eng->q2_experts_fd >= 0) { close(eng->q2_experts_fd); eng->q2_experts_fd = -1; }
    if (eng->q1_experts_fd >= 0) { close(eng->q1_experts_fd); eng->q1_experts_fd = -1; }
    for (int l = 0; l < 40; l++)
        for (int e = 0; e < 256; e++) {
            eng->ram_q2_slot_of[l][e] = -1;
            eng->ram_q1_slot_of[l][e] = -1;
        }
    eng->ram_q2_slots = ram_q2_slots;
    if (ram_q2_slots > 0) {
        if (posix_memalign((void **)&eng->ram_q2_pool, 64, (size_t)ram_q2_slots * Q2_EXP_BYTES) != 0) exit(1);
    }
    eng->ram_q1_slots = ram_q1_slots;
    if (ram_q1_slots > 0) {
        if (posix_memalign((void **)&eng->ram_q1_pool, 64, (size_t)ram_q1_slots * Q1_EXP_BYTES) != 0) exit(1);
    }
    if (q2_bin_path && q2_bin_path[0]) eng->q2_experts_fd = open(q2_bin_path, O_RDONLY);
    if (q1_bin_path && q1_bin_path[0]) eng->q1_experts_fd = open(q1_bin_path, O_RDONLY);
}

void q4_v14_load_lowbit_experts(
    void *handle,
    const int *ram2_l, const int *ram2_e, int n_ram2,
    const int *ram1_l, const int *ram1_e, int n_ram1
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    for (int l = 0; l < 40; l++)
        for (int e = 0; e < 256; e++) {
            eng->ram_q2_slot_of[l][e] = -1;
            eng->ram_q1_slot_of[l][e] = -1;
        }
    uint8_t *tmp_prog = NULL;
    if ((n_ram2 > 0 && eng->q2_experts_fd < 0) || (n_ram1 > 0 && eng->q1_experts_fd < 0)) {
        if (posix_memalign((void **)&tmp_prog, 4096, INT5_EXP_BYTES) != 0) exit(1);
    }
    int n2 = (n_ram2 < eng->ram_q2_slots) ? n_ram2 : eng->ram_q2_slots;
    for (int i = 0; i < n2; i++) {
        int l = ram2_l[i], e = ram2_e[i];
        uint8_t *dst = eng->ram_q2_pool + (size_t)i * Q2_EXP_BYTES;
        if (eng->q2_experts_fd >= 0) {
            off_t off = ((off_t)l * 256 + e) * (off_t)Q2_EXP_BYTES;
            if (pread(eng->q2_experts_fd, dst, Q2_EXP_BYTES, off) != (ssize_t)Q2_EXP_BYTES) exit(1);
        } else {
            off_t off = ((off_t)l * 256 + e) * (off_t)INT5_EXP_BYTES;
            if (pread(eng->experts_fd, tmp_prog, INT5_EXP_BYTES, off) != (ssize_t)INT5_EXP_BYTES) exit(1);
            cpu_quantize_prog_to_q2(tmp_prog, dst);
        }
        eng->ram_q2_slot_of[l][e] = i;
    }
    int n1 = (n_ram1 < eng->ram_q1_slots) ? n_ram1 : eng->ram_q1_slots;
    for (int i = 0; i < n1; i++) {
        int l = ram1_l[i], e = ram1_e[i];
        uint8_t *dst = eng->ram_q1_pool + (size_t)i * Q1_EXP_BYTES;
        if (eng->q1_experts_fd >= 0) {
            off_t off = ((off_t)l * 256 + e) * (off_t)Q1_EXP_BYTES;
            if (pread(eng->q1_experts_fd, dst, Q1_EXP_BYTES, off) != (ssize_t)Q1_EXP_BYTES) exit(1);
        } else {
            off_t off = ((off_t)l * 256 + e) * (off_t)INT5_EXP_BYTES;
            if (pread(eng->experts_fd, tmp_prog, INT5_EXP_BYTES, off) != (ssize_t)INT5_EXP_BYTES) exit(1);
            cpu_quantize_prog_to_q1(tmp_prog, dst);
        }
        eng->ram_q1_slot_of[l][e] = i;
    }
    if (tmp_prog) free(tmp_prog);
}

void q4_v14_set_nvme_quant_mode(void *handle, int mode) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->nvme_quant_mode = mode;
}

void q4_v14_set_nvme_sim(void *handle, double bw_gbps, double lat_us) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->sim_nvme_bw_gbps = bw_gbps;
    eng->sim_nvme_lat_us = lat_us;
    if (eng->nvme_pf) nvme_pf_set_sim(eng->nvme_pf, bw_gbps, lat_us);
}

void q4_v14_set_tier_routing(
    void *handle, int enabled, int core_k,
    float bias_t2, float bias_t3, float margin_t2, float margin_t3,
    float drop_t3_w_thresh, float cold_q4_thresh, int force_plane_a
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->tier_cfg.enabled = enabled;
    eng->tier_cfg.core_k = core_k;
    eng->tier_cfg.cold_q4_thresh = cold_q4_thresh;
    eng->tier_cfg.force_plane_a = force_plane_a;
    for (int l = 0; l < 40; l++) {
        eng->tier_cfg.bias_t2[l] = bias_t2;
        eng->tier_cfg.bias_t3[l] = bias_t3;
        eng->tier_cfg.margin_t2[l] = margin_t2;
        eng->tier_cfg.margin_t3[l] = margin_t3;
        eng->tier_cfg.drop_t3_w_thresh[l] = drop_t3_w_thresh;
    }
}

void q4_v14_set_tier_routing_arrays(
    void *handle, int enabled, int core_k,
    const float *bias_t2, const float *bias_t3,
    const float *margin_t2, const float *margin_t3,
    const float *drop_t3_w_thresh, float cold_q4_thresh, int force_plane_a
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->tier_cfg.enabled = enabled;
    eng->tier_cfg.core_k = core_k;
    eng->tier_cfg.cold_q4_thresh = cold_q4_thresh;
    eng->tier_cfg.force_plane_a = force_plane_a;
    eng->tier_cfg.coalesce_bonus = 0.0f;
    memset(eng->tier_cfg.coalesce_margin, 0, 40 * sizeof(float));
    memcpy(eng->tier_cfg.bias_t2, bias_t2, 40 * sizeof(float));
    memcpy(eng->tier_cfg.bias_t3, bias_t3, 40 * sizeof(float));
    memcpy(eng->tier_cfg.margin_t2, margin_t2, 40 * sizeof(float));
    memcpy(eng->tier_cfg.margin_t3, margin_t3, 40 * sizeof(float));
    memcpy(eng->tier_cfg.drop_t3_w_thresh, drop_t3_w_thresh, 40 * sizeof(float));
}

void q4_v14_set_prefill_routing_arrays(
    void *handle, int enabled, int core_k,
    const float *bias_t2, const float *bias_t3,
    const float *margin_t2, const float *margin_t3,
    const float *drop_t3_w_thresh,
    const float *coalesce_margin, float coalesce_bonus,
    float cold_q4_thresh, int force_plane_a
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->use_separate_prefill_cfg = 1;
    eng->prefill_tier_cfg.enabled = enabled;
    eng->prefill_tier_cfg.core_k = core_k;
    eng->prefill_tier_cfg.coalesce_bonus = coalesce_bonus;
    eng->prefill_tier_cfg.cold_q4_thresh = cold_q4_thresh;
    eng->prefill_tier_cfg.force_plane_a = force_plane_a;
    memcpy(eng->prefill_tier_cfg.bias_t2, bias_t2, 40 * sizeof(float));
    memcpy(eng->prefill_tier_cfg.bias_t3, bias_t3, 40 * sizeof(float));
    memcpy(eng->prefill_tier_cfg.margin_t2, margin_t2, 40 * sizeof(float));
    memcpy(eng->prefill_tier_cfg.margin_t3, margin_t3, 40 * sizeof(float));
    memcpy(eng->prefill_tier_cfg.drop_t3_w_thresh, drop_t3_w_thresh, 40 * sizeof(float));
    if (coalesce_margin) memcpy(eng->prefill_tier_cfg.coalesce_margin, coalesce_margin, 40 * sizeof(float));
    else memset(eng->prefill_tier_cfg.coalesce_margin, 0, 40 * sizeof(float));
}

void q4_v14_clear_prefill_routing(void *handle) {
    ((q4_mtp_eng_t *)handle)->use_separate_prefill_cfg = 0;
}

int q4_v14_load_mep_sidecar(void *handle, const char *path) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, f) != 6 || hdr[0] != 0x4D455031U) { fclose(f); return -2; }
    const size_t head_elems = 2048 + 2048 + 512ULL * 2048 + 512 + 512ULL * 2048 + 512 +
                              1024ULL * 512 + 1024 + 512ULL * 1024 + 512 + 512 + 10240ULL * 512 + 10240;
    const size_t head_bytes = head_elems * sizeof(__half);
    void *h_tmp = malloc(head_bytes);
    if (!h_tmp) { fclose(f); return -3; }

    __half *d_micro = NULL, *d_macro = NULL;
    CUDA_CHECK(cudaMalloc(&d_micro, head_bytes));
    if (fread(h_tmp, 1, head_bytes, f) != head_bytes) { free(h_tmp); fclose(f); return -4; }
    CUDA_CHECK(cudaMemcpy(d_micro, h_tmp, head_bytes, cudaMemcpyHostToDevice));
    bind_mep_head_ptrs(&eng->mep.micro, d_micro);

    CUDA_CHECK(cudaMalloc(&d_macro, head_bytes));
    if (fread(h_tmp, 1, head_bytes, f) != head_bytes) { free(h_tmp); fclose(f); return -5; }
    CUDA_CHECK(cudaMemcpy(d_macro, h_tmp, head_bytes, cudaMemcpyHostToDevice));
    bind_mep_head_ptrs(&eng->mep.macro, d_macro);

    free(h_tmp);
    fclose(f);

    CUDA_CHECK(cudaMalloc(&eng->mep.d_emb_cur, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->mep.d_emb_prev, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->mep.d_norm1, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->mep.d_norm2, 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->mep.d_h0, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->mep.d_h1, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->mep.d_h2, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->mep.d_logits, 10240 * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(&eng->mep.h_logits, 10240 * sizeof(float), cudaHostAllocDefault));
    eng->mep.loaded = 1;
    return 0;
}

void q4_v14_set_mep_prefetch(void *handle, int enabled, int k, float min_prob, float auto_miss_thresh) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->mep_pf_enabled = enabled;
    eng->mep_pf_k = k;
    eng->mep_pf_min_prob = min_prob;
    eng->mep_pf_auto_miss_thresh = auto_miss_thresh;
}

void q4_v14_reset(void *handle) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    cudaStream_t cs = eng->compute_stream;
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (!lp->is_full_attn) {
            CUDA_CHECK(cudaMemsetAsync(lp->conv_state, 0, 8192 * 4 * sizeof(float), cs));
            CUDA_CHECK(cudaMemsetAsync(lp->rec_state, 0, 32 * 128 * 128 * sizeof(float), cs));
        }
    }
    CUDA_CHECK(cudaMemsetAsync(eng->ple_conv_ring, 0, 8192 * 10 * sizeof(float), cs));
    CUDA_CHECK(cudaMemsetAsync(eng->d_hi_last, 0, 8192 * sizeof(float), cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->pos = 0;
    eng->seg_len = 0;
    eng->tok_hist[0] = eng->ple_eos_id; eng->tok_hist[1] = eng->ple_eos_id; eng->tok_hist[2] = eng->ple_eos_id;
    eng->mep_prev_tok = -1;
    eng->n_fix = 0;
}

void q4_v14_reset_stats(void *handle) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    eng->stat_tokens = 0;
    eng->stat_gpu_hits = eng->stat_ram_int5_hits = eng->stat_ram_q4_hits = eng->stat_nvme_misses = eng->stat_pf_hits = 0;
    eng->stat_t2_swaps = eng->stat_t3_swaps = eng->stat_t3_drops = 0;
    eng->stat_batch_coalesces = eng->stat_prefill_unique_experts = eng->stat_prefill_assignments = 0;
    eng->stat_mtp_steps = eng->stat_mtp_proposed = eng->stat_mtp_accepted = 0;
    eng->stat_nvme_ms = eng->stat_cpu_ms = eng->stat_ple_ms = eng->stat_mep_ms = eng->stat_mtp_ms = eng->stat_total_ms = 0.0;
    eng->stat_ssd_bytes = 0.0;
    eng->mep_miss_ema = 0.10f;
}

void q4_v14_get_stats(void *handle, uint64_t *u64_out, double *f64_out) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    u64_out[0] = eng->stat_tokens;
    u64_out[1] = eng->stat_gpu_hits;
    u64_out[2] = eng->stat_ram_int5_hits;
    u64_out[3] = eng->stat_ram_q4_hits;
    u64_out[4] = eng->stat_nvme_misses;
    u64_out[5] = eng->stat_pf_hits;
    u64_out[6] = eng->stat_t2_swaps;
    u64_out[7] = eng->stat_t3_swaps;
    u64_out[8] = eng->stat_t3_drops;
    u64_out[9] = eng->stat_mtp_steps;
    u64_out[10] = eng->stat_mtp_proposed;
    u64_out[11] = eng->stat_mtp_accepted;
    f64_out[0] = eng->stat_nvme_ms;
    f64_out[1] = eng->stat_cpu_ms;
    f64_out[2] = eng->stat_ple_ms;
    f64_out[3] = eng->stat_mep_ms;
    f64_out[4] = eng->stat_total_ms;
    f64_out[5] = eng->stat_mtp_ms;
    f64_out[6] = eng->stat_ssd_bytes;
}

void q4_v14_get_es_stats(void *handle, uint64_t *u64_out3) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    u64_out3[0] = eng->stat_batch_coalesces;
    u64_out3[1] = eng->stat_prefill_unique_experts;
    u64_out3[2] = eng->stat_prefill_assignments;
}

int q4_v14_get_pos(void *handle) {
    return ((q4_mtp_eng_t *)handle)->pos;
}

int q4_v14_step_token(void *handle, int token_id, int compute_logits, int disable_ple) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    cudaStream_t cs = eng->compute_stream;
    // Keep MTP KV cache synchronized during prefill/B=1 steps when MTP is loaded!
    if (eng->mtp.loaded && eng->pos > 0) {
        run_q4_mtp_forward(eng, &token_id, 1, eng->pos - 1, eng->d_hi_last, 0);
    }
    int pick = -1;
    run_main_forward_batch(eng, &token_id, 1, eng->pos, compute_logits, disable_ple, 0, 0, &pick);
    CUDA_CHECK(cudaMemcpyAsync(eng->d_hi_last, eng->d_hi, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->pos++;
    eng->stat_tokens++;
    eng->n_fix = 0;
    return pick;
}

// Fast batched prefill / evaluation (B = 1..4)
int q4_v14_step_batch(void *handle, const int *toks, int B, int compute_logits, int disable_ple, int *out_picks) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    if (B <= 0 || B > MAX_B) return -1;
    cudaStream_t cs = eng->compute_stream;

    // If MTP is loaded, advance MTP KV cache for positions [pos-1 .. pos+B-2] after main pass or token-by-token
    // First token uses eng->d_hi_last (if pos > 0); tokens 1..B-1 use eng->d_hi[0..B-2] from this main batch!
    int pos0 = eng->pos;
    if (eng->mtp.loaded && pos0 > 0) {
        run_q4_mtp_forward(eng, &toks[0], 1, pos0 - 1, eng->d_hi_last, 0);
    }
    run_main_forward_batch(eng, toks, B, pos0, compute_logits, disable_ple, 0, 1, out_picks);
    if (eng->mtp.loaded && B > 1) {
        run_q4_mtp_forward(eng, toks + 1, B - 1, pos0, eng->d_hi, 0);
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_hi_last, eng->d_hi + (size_t)(B - 1) * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->pos += B;
    eng->stat_tokens += (uint64_t)B;
    eng->n_fix = 0;
    return out_picks ? out_picks[B - 1] : -1;
}

// M2: Native Qwen4 MTP-2 Speculative Decode Step!
// Given x_tok (the token just produced at pos-1, with main HC state in d_hi_last),
// proposes D_drafts tokens via Qwen4's native MTP head, verifies B = D_drafts + 1 in ONE batched pass,
// rolls back GDN + PLE state cleanly on partial acceptance, and returns count of committed tokens (1..D_drafts+1).
int q4_v14_spec_step(void *handle, int x_tok, int D_drafts, int disable_ple, int *out_toks, int *out_accepted) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    if (!eng->mtp.loaded || D_drafts <= 0 || eng->pos == 0) {
        int nxt = q4_v14_step_token(handle, x_tok, 1, disable_ple);
        out_toks[0] = nxt;
        if (out_accepted) *out_accepted = 0;
        return 1;
    }
    if (D_drafts > MAX_B - 1) D_drafts = MAX_B - 1;
    cudaStream_t cs = eng->compute_stream;
    uint64_t step_t0 = now_ns();

    // 1. Catch up MTP KV cache for any deferred accepted tokens + run Draft 0 using (x_tok, d_hi_last) at pos - 1
    int mtp_toks[MAX_B];
    int T0 = eng->n_fix + 1;
    for (int i = 0; i < eng->n_fix; i++) mtp_toks[i] = eng->fix_toks[i];
    mtp_toks[eng->n_fix] = x_tok;
    CUDA_CHECK(cudaMemcpyAsync(
        eng->d_hi_main_prev + (size_t)eng->n_fix * 8192, eng->d_hi_last,
        8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs
    ));

    int drafts[MAX_B];
    // Position for mtp_toks[0] is (eng->pos - 1 - eng->n_fix)
    drafts[0] = run_q4_mtp_forward(eng, mtp_toks, T0, eng->pos - 1 - eng->n_fix, eng->d_hi_main_prev, 1);

    // 2. Autoregressive MTP-2 (d = 1..D_drafts-1): feed MTP's own 4-stream HC state d_mtp_hi back into MTP!
    int last_row = T0 - 1;
    for (int d = 1; d < D_drafts; d++) {
        CUDA_CHECK(cudaMemcpyAsync(
            eng->d_hi_main_prev, eng->d_mtp_hi + (size_t)last_row * 8192,
            8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs
        ));
        drafts[d] = run_q4_mtp_forward(eng, &drafts[d - 1], 1, eng->pos - 1 + d, eng->d_hi_main_prev, 1);
        last_row = 0;
    }

    // 3. Snapshot host PLE n-gram state before batched verify
    int64_t saved_hist[3];
    memcpy(saved_hist, eng->tok_hist, sizeof(saved_hist));
    int saved_seg_len = eng->seg_len;

    // 4. Verify B = D_drafts + 1 tokens in ONE batched main-model pass!
    int B = D_drafts + 1;
    int ver_toks[MAX_B];
    ver_toks[0] = x_tok;
    for (int d = 0; d < D_drafts; d++) ver_toks[1 + d] = drafts[d];
    int picks[MAX_B];
    run_main_forward_batch(eng, ver_toks, B, eng->pos, 1, disable_ple, 1, 0, picks);

    // 5. Greedy verification: accept longest matching prefix
    int a = 0;
    while (a < D_drafts && picks[a] == drafts[a]) a++;

    // 6. Rollback GDN + PLE state if any draft was rejected
    if (a < D_drafts) {
        rollback_gdn_states(eng, a + 1);
        if (!disable_ple && eng->ple_fds[0] >= 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                eng->ple_conv_ring, eng->snap_ple_ring[a], 8192 * 10 * sizeof(float), cudaMemcpyDeviceToDevice, cs
            ));
        }
        // Restore host PLE n-gram state to exact state after ver_toks[0..a]
        memcpy(eng->tok_hist, saved_hist, sizeof(saved_hist));
        eng->seg_len = saved_seg_len;
        for (int i = 0; i <= a; i++) ple_advance_state(eng, ver_toks[i]);
    }

    // 7. Save main HC states for next step's MTP catchup & update d_hi_last
    if (a > 0) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_hi_main_prev, eng->d_hi, (size_t)a * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
        for (int i = 0; i < a; i++) eng->fix_toks[i] = drafts[i];
    }
    eng->n_fix = a;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_hi_last, eng->d_hi + (size_t)a * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));

    eng->pos += a + 1;
    eng->stat_tokens += (uint64_t)(a + 1);
    eng->stat_mtp_steps++;
    eng->stat_mtp_proposed += (uint64_t)D_drafts;
    eng->stat_mtp_accepted += (uint64_t)a;
    // Note: run_main_forward_batch added main time; add MTP time delta if needed (already tracked in stat_mtp_ms)
    (void)step_t0;

    for (int i = 0; i < a; i++) out_toks[i] = drafts[i];
    out_toks[a] = picks[a];
    if (out_accepted) *out_accepted = a;
    return a + 1;
}

// Fast GPU-side Prefill + Continuation Decode ES Probe (zero 4MB PCIe logit copies!)
// Evaluates toks[0 .. n_prefill-1] in batches of B_prefill (using prefill_tier_cfg),
// then toks[n_prefill .. n_toks-2] at B=1 (using tier_cfg), computing exact GPU cross-entropy NLLs.
// out9 = [prompt_nll, prefill_tok_s, cont_nll, decode_tok_s, batch_reuse, unique_per_tok, pf_nvme_pct, dec_nvme_pct, coalesces_per_tok]
void q4_v14_eval_prefill_decode_probe(
    void *handle, const int *toks, int n_toks, int n_prefill, int B_prefill, int disable_ple, double *out9
) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    cudaStream_t cs = eng->compute_stream;
    if (B_prefill < 1) B_prefill = 1;
    if (B_prefill > MAX_B) B_prefill = MAX_B;
    if (n_prefill >= n_toks) n_prefill = n_toks - 1;
    if (n_prefill < 1) n_prefill = 1;

    // Save cumulative live telemetry counters so background ES probes never zero out HUD stats!
    uint64_t sv_tokens = eng->stat_tokens;
    uint64_t sv_gpu = eng->stat_gpu_hits, sv_r5 = eng->stat_ram_int5_hits, sv_r4 = eng->stat_ram_q4_hits;
    uint64_t sv_nv = eng->stat_nvme_misses, sv_pf = eng->stat_pf_hits;
    uint64_t sv_t2 = eng->stat_t2_swaps, sv_t3 = eng->stat_t3_swaps, sv_dr = eng->stat_t3_drops;
    uint64_t sv_co = eng->stat_batch_coalesces, sv_pu = eng->stat_prefill_unique_experts, sv_pa = eng->stat_prefill_assignments;
    uint64_t sv_ms = eng->stat_mtp_steps, sv_mp = eng->stat_mtp_proposed, sv_ma = eng->stat_mtp_accepted;
    double sv_nv_ms = eng->stat_nvme_ms, sv_cp_ms = eng->stat_cpu_ms, sv_pl_ms = eng->stat_ple_ms;
    double sv_me_ms = eng->stat_mep_ms, sv_mt_ms = eng->stat_mtp_ms, sv_to_ms = eng->stat_total_ms, sv_sb = eng->stat_ssd_bytes;

    q4_v14_reset(handle);
    q4_v14_reset_stats(handle);

    // 1. Batched Prefill over toks[0 .. n_prefill-1] -> targets toks[1 .. n_prefill]
    double pf_nll_sum = 0.0;
    int pf_cnt = 0;
    uint64_t pf_t0 = now_ns();
    int i = 0;
    while (i < n_prefill) {
        int b = (n_prefill - i >= B_prefill) ? B_prefill : (n_prefill - i);
        run_main_forward_batch(eng, toks + i, b, eng->pos, 1, disable_ple, 0, 1, NULL);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_probe_targets, toks + i + 1, (size_t)b * sizeof(int), cudaMemcpyHostToDevice, cs));
        nll_from_logits_batch_kernel<<<b, 256, 0, cs>>>(eng->d_logits, eng->V, eng->d_probe_targets, eng->d_probe_nll);
        CUDA_CHECK(cudaMemcpyAsync(eng->h_probe_nll, eng->d_probe_nll, (size_t)b * sizeof(float), cudaMemcpyDeviceToHost, cs));
        CUDA_CHECK(cudaStreamSynchronize(cs));
        for (int j = 0; j < b; j++) pf_nll_sum += (double)eng->h_probe_nll[j];
        pf_cnt += b;
        eng->pos += b;
        eng->stat_tokens += (uint64_t)b;
        i += b;
    }
    double pf_ms = (double)(now_ns() - pf_t0) / 1e6;
    uint64_t pf_gpu = eng->stat_gpu_hits;
    uint64_t pf_ram = eng->stat_ram_int5_hits + eng->stat_ram_q4_hits;
    uint64_t pf_nvme = eng->stat_nvme_misses + eng->stat_pf_hits;
    uint64_t pf_tot_exp = (pf_gpu + pf_ram + pf_nvme) ? (pf_gpu + pf_ram + pf_nvme) : 1;
    double batch_reuse = (eng->stat_prefill_unique_experts > 0)
        ? ((double)eng->stat_prefill_assignments / (double)eng->stat_prefill_unique_experts) : 1.0;
    double unique_per_tok = (pf_cnt > 0)
        ? ((double)eng->stat_prefill_unique_experts / (40.0 * (double)pf_cnt)) : 8.0;
    double coal_per_tok = (pf_cnt > 0) ? ((double)eng->stat_batch_coalesces / (double)pf_cnt) : 0.0;

    // 2. Continuation Decode (B=1) over toks[n_prefill .. n_toks-2] -> targets toks[n_prefill+1 .. n_toks-1]
    uint64_t d_gpu0 = eng->stat_gpu_hits;
    uint64_t d_ram0 = eng->stat_ram_int5_hits + eng->stat_ram_q4_hits;
    uint64_t d_nvme0 = eng->stat_nvme_misses + eng->stat_pf_hits;

    double dec_nll_sum = 0.0;
    int dec_cnt = 0;
    uint64_t dec_t0 = now_ns();
    for (int p = n_prefill; p < n_toks - 1; p++) {
        int tk = toks[p];
        run_main_forward_batch(eng, &tk, 1, eng->pos, 1, disable_ple, 0, 0, NULL);
        int tgt = toks[p + 1];
        CUDA_CHECK(cudaMemcpyAsync(eng->d_probe_targets, &tgt, sizeof(int), cudaMemcpyHostToDevice, cs));
        nll_from_logits_batch_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, eng->d_probe_targets, eng->d_probe_nll);
        CUDA_CHECK(cudaMemcpyAsync(eng->h_probe_nll, eng->d_probe_nll, sizeof(float), cudaMemcpyDeviceToHost, cs));
        CUDA_CHECK(cudaStreamSynchronize(cs));
        dec_nll_sum += (double)eng->h_probe_nll[0];
        dec_cnt++;
        eng->pos++;
        eng->stat_tokens++;
    }
    double dec_ms = (double)(now_ns() - dec_t0) / 1e6;
    uint64_t d_gpu = eng->stat_gpu_hits - d_gpu0;
    uint64_t d_ram = (eng->stat_ram_int5_hits + eng->stat_ram_q4_hits) - d_ram0;
    uint64_t d_nvme = (eng->stat_nvme_misses + eng->stat_pf_hits) - d_nvme0;
    uint64_t d_tot_exp = (d_gpu + d_ram + d_nvme) ? (d_gpu + d_ram + d_nvme) : 1;

    // Restore cumulative live telemetry counters
    eng->stat_tokens = sv_tokens;
    eng->stat_gpu_hits = sv_gpu; eng->stat_ram_int5_hits = sv_r5; eng->stat_ram_q4_hits = sv_r4;
    eng->stat_nvme_misses = sv_nv; eng->stat_pf_hits = sv_pf;
    eng->stat_t2_swaps = sv_t2; eng->stat_t3_swaps = sv_t3; eng->stat_t3_drops = sv_dr;
    eng->stat_batch_coalesces = sv_co; eng->stat_prefill_unique_experts = sv_pu; eng->stat_prefill_assignments = sv_pa;
    eng->stat_mtp_steps = sv_ms; eng->stat_mtp_proposed = sv_mp; eng->stat_mtp_accepted = sv_ma;
    eng->stat_nvme_ms = sv_nv_ms; eng->stat_cpu_ms = sv_cp_ms; eng->stat_ple_ms = sv_pl_ms;
    eng->stat_mep_ms = sv_me_ms; eng->stat_mtp_ms = sv_mt_ms; eng->stat_total_ms = sv_to_ms; eng->stat_ssd_bytes = sv_sb;

    out9[0] = (pf_cnt > 0) ? (pf_nll_sum / (double)pf_cnt) : 0.0;
    out9[1] = (pf_ms > 1e-6) ? ((double)pf_cnt * 1000.0 / pf_ms) : 0.0;
    out9[2] = (dec_cnt > 0) ? (dec_nll_sum / (double)dec_cnt) : 0.0;
    out9[3] = (dec_ms > 1e-6) ? ((double)dec_cnt * 1000.0 / dec_ms) : 0.0;
    out9[4] = batch_reuse;
    out9[5] = unique_per_tok;
    out9[6] = 100.0 * (double)pf_nvme / (double)pf_tot_exp;
    out9[7] = 100.0 * (double)d_nvme / (double)d_tot_exp;
    out9[8] = coal_per_tok;
}

// Copies logits for batch slot `slot` (default 0 for step_token, or `a` after spec_step)
void q4_v14_copy_logits(void *handle, float *host_dst) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    CUDA_CHECK(cudaMemcpy(host_dst, eng->d_logits, (size_t)eng->V * sizeof(float), cudaMemcpyDeviceToHost));
}

void q4_v14_copy_logits_slot(void *handle, int slot, float *host_dst) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    if (slot < 0 || slot >= MAX_B) slot = 0;
    CUDA_CHECK(cudaMemcpy(host_dst, eng->d_logits + (size_t)slot * eng->V, (size_t)eng->V * sizeof(float), cudaMemcpyDeviceToHost));
}

// ============================================================================
// KV + GDN + PLE Prefix Snapshot API (for instant multi-turn prefix reuse!)
// ============================================================================

typedef struct {
    int pos;
    int seg_len;
    int64_t tok_hist[3];
    int n_fix;
    int fix_toks[MAX_B];
    float hi_last[8192];
    float ple_conv_ring[8192 * 10];
    // Followed by:
    //   30 GDN layers * (8192*4 + 32*128*128) floats
    //   10 Full-Attn layers * 2 * (2 * pos * 256) bf16
    //   1 MTP layer (if loaded) * 2 * (2 * pos * 256) bf16
} q4_snapshot_hdr_t;

void *q4_v14_save_snapshot(void *handle) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    int pos = eng->pos;
    int n_gdn = 0, n_fa = 0;
    for (int l = 0; l < eng->n_layers; l++) {
        if (eng->layers[l].is_full_attn) n_fa++; else n_gdn++;
    }
    size_t gdn_layer_bytes = (8192 * 4 + 32 * 128 * 128) * sizeof(float);
    size_t fa_kv_bytes = (size_t)2 * pos * 256 * sizeof(__nv_bfloat16);
    int n_kv_blocks = n_fa + (eng->mtp.loaded ? 1 : 0);
    size_t total = sizeof(q4_snapshot_hdr_t) + (size_t)n_gdn * gdn_layer_bytes + (size_t)n_kv_blocks * 2 * fa_kv_bytes;

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return NULL;
    q4_snapshot_hdr_t *hdr = (q4_snapshot_hdr_t *)buf;
    hdr->pos = pos;
    hdr->seg_len = eng->seg_len;
    memcpy(hdr->tok_hist, eng->tok_hist, sizeof(hdr->tok_hist));
    hdr->n_fix = eng->n_fix;
    memcpy(hdr->fix_toks, eng->fix_toks, sizeof(hdr->fix_toks));

    CUDA_CHECK(cudaStreamSynchronize(eng->compute_stream));
    CUDA_CHECK(cudaMemcpy(hdr->hi_last, eng->d_hi_last, sizeof(hdr->hi_last), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hdr->ple_conv_ring, eng->ple_conv_ring, sizeof(hdr->ple_conv_ring), cudaMemcpyDeviceToHost));

    uint8_t *p = buf + sizeof(q4_snapshot_hdr_t);
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (!lp->is_full_attn) {
            CUDA_CHECK(cudaMemcpy(p, lp->conv_state, 8192 * 4 * sizeof(float), cudaMemcpyDeviceToHost));
            p += 8192 * 4 * sizeof(float);
            CUDA_CHECK(cudaMemcpy(p, lp->rec_state, 32 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToHost));
            p += 32 * 128 * 128 * sizeof(float);
        }
    }
    if (pos > 0) {
        for (int l = 0; l < eng->n_layers; l++) {
            q4_layer_t *lp = &eng->layers[l];
            if (!lp->is_full_attn) continue;
            for (int kvh = 0; kvh < 2; kvh++) {
                size_t row_bytes = (size_t)pos * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpy(p, lp->kv_k + (size_t)kvh * eng->max_seq * 256, row_bytes, cudaMemcpyDeviceToHost));
                p += row_bytes;
                CUDA_CHECK(cudaMemcpy(p, lp->kv_v + (size_t)kvh * eng->max_seq * 256, row_bytes, cudaMemcpyDeviceToHost));
                p += row_bytes;
            }
        }
        if (eng->mtp.loaded) {
            for (int kvh = 0; kvh < 2; kvh++) {
                size_t row_bytes = (size_t)pos * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpy(p, eng->mtp.kv_k + (size_t)kvh * eng->max_seq * 256, row_bytes, cudaMemcpyDeviceToHost));
                p += row_bytes;
                CUDA_CHECK(cudaMemcpy(p, eng->mtp.kv_v + (size_t)kvh * eng->max_seq * 256, row_bytes, cudaMemcpyDeviceToHost));
                p += row_bytes;
            }
        }
    }
    return buf;
}

void q4_v14_restore_snapshot(void *handle, const void *snap_ptr) {
    if (!handle || !snap_ptr) return;
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    const uint8_t *buf = (const uint8_t *)snap_ptr;
    const q4_snapshot_hdr_t *hdr = (const q4_snapshot_hdr_t *)buf;
    int pos = hdr->pos;

    eng->pos = pos;
    eng->seg_len = hdr->seg_len;
    memcpy(eng->tok_hist, hdr->tok_hist, sizeof(eng->tok_hist));
    eng->n_fix = hdr->n_fix;
    memcpy(eng->fix_toks, hdr->fix_toks, sizeof(eng->fix_toks));
    eng->mep_prev_tok = -1;

    cudaStream_t cs = eng->compute_stream;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_hi_last, hdr->hi_last, sizeof(hdr->hi_last), cudaMemcpyHostToDevice, cs));
    CUDA_CHECK(cudaMemcpyAsync(eng->ple_conv_ring, hdr->ple_conv_ring, sizeof(hdr->ple_conv_ring), cudaMemcpyHostToDevice, cs));

    const uint8_t *p = buf + sizeof(q4_snapshot_hdr_t);
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (!lp->is_full_attn) {
            CUDA_CHECK(cudaMemcpyAsync(lp->conv_state, p, 8192 * 4 * sizeof(float), cudaMemcpyHostToDevice, cs));
            p += 8192 * 4 * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(lp->rec_state, p, 32 * 128 * 128 * sizeof(float), cudaMemcpyHostToDevice, cs));
            p += 32 * 128 * 128 * sizeof(float);
        }
    }
    if (pos > 0) {
        for (int l = 0; l < eng->n_layers; l++) {
            q4_layer_t *lp = &eng->layers[l];
            if (!lp->is_full_attn) continue;
            for (int kvh = 0; kvh < 2; kvh++) {
                size_t row_bytes = (size_t)pos * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpyAsync(lp->kv_k + (size_t)kvh * eng->max_seq * 256, p, row_bytes, cudaMemcpyHostToDevice, cs));
                p += row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(lp->kv_v + (size_t)kvh * eng->max_seq * 256, p, row_bytes, cudaMemcpyHostToDevice, cs));
                p += row_bytes;
            }
        }
        if (eng->mtp.loaded) {
            for (int kvh = 0; kvh < 2; kvh++) {
                size_t row_bytes = (size_t)pos * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpyAsync(eng->mtp.kv_k + (size_t)kvh * eng->max_seq * 256, p, row_bytes, cudaMemcpyHostToDevice, cs));
                p += row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(eng->mtp.kv_v + (size_t)kvh * eng->max_seq * 256, p, row_bytes, cudaMemcpyHostToDevice, cs));
                p += row_bytes;
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(cs));
}

void q4_v14_free_snapshot(void *snap_ptr) {
    free(snap_ptr);
}

void q4_v14_destroy(void *handle) {
    q4_mtp_eng_t *eng = (q4_mtp_eng_t *)handle;
    if (!eng) return;
    if (eng->nvme_pf) nvme_pf_destroy(eng->nvme_pf);
    if (eng->cpu_pool) cpu_moe_pool_destroy(eng->cpu_pool);
    close(eng->experts_fd);
    close(eng->embed_fd);
    if (eng->ple_fds[0] >= 0) close(eng->ple_fds[0]);
    if (eng->ple_fds[1] >= 0) close(eng->ple_fds[1]);
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (lp->conv_state) {
            cudaFree(lp->conv_state); cudaFree(lp->rec_state);
            cudaFree(lp->snap_conv); cudaFree(lp->snap_rec);
            cudaFree(lp->saved_qkv); cudaFree(lp->saved_a); cudaFree(lp->saved_b);
        }
        if (lp->kv_k) { cudaFree(lp->kv_k); cudaFree(lp->kv_v); }
    }
    if (eng->mtp.loaded) {
        if (eng->mtp.kv_k) cudaFree(eng->mtp.kv_k);
        if (eng->mtp.kv_v) cudaFree(eng->mtp.kv_v);
        if (eng->mtp.vram_pool_q4) cudaFree(eng->mtp.vram_pool_q4);
        if (eng->mtp.host_all_q4) free(eng->mtp.host_all_q4);
    }
    if (eng->vram_pool) cudaFree(eng->vram_pool);
    if (eng->ram_int5_pool) free(eng->ram_int5_pool);
    if (eng->ram_q2_pool) free(eng->ram_q2_pool);
    if (eng->ram_q1_pool) free(eng->ram_q1_pool);
    if (eng->q2_experts_fd >= 0) close(eng->q2_experts_fd);
    if (eng->q1_experts_fd >= 0) close(eng->q1_experts_fd);
    if (eng->ram_q4hi_pool) free(eng->ram_q4hi_pool);
    for (int i = 0; i < MAX_U; i++) if (eng->nvme_scratch[i]) free(eng->nvme_scratch[i]);
    for (int b = 0; b < MAX_B; b++) if (eng->snap_ple_ring[b]) cudaFree(eng->snap_ple_ring[b]);
    free_act_q8(&eng->q8_x);
    free_act_q8(&eng->q8_h);
    free_act_q8(&eng->q8_dense);
    cudaFree(eng->d_hi); cudaFree(eng->d_hi_norm); cudaFree(eng->d_hc_mid); cudaFree(eng->d_hc_up); cudaFree(eng->d_inj);
    cudaFree(eng->d_xn); cudaFree(eng->d_block_out);
    cudaFree(eng->d_qkv); cudaFree(eng->d_qkv_conv); cudaFree(eng->d_z); cudaFree(eng->d_a); cudaFree(eng->d_b); cudaFree(eng->d_attn_core);
    cudaFree(eng->d_fa_q); cudaFree(eng->d_fa_k); cudaFree(eng->d_fa_v);
    cudaFree(eng->d_sh_h); cudaFree(eng->d_sh_out); cudaFree(eng->d_sh_logit);
    cudaFree(eng->d_ple_emb); cudaFree(eng->d_ple_k); cudaFree(eng->d_ple_kn); cudaFree(eng->d_ple_qn);
    cudaFree(eng->d_ple_val); cudaFree(eng->d_ple_gv); cudaFree(eng->d_ple_gvn); cudaFree(eng->ple_conv_ring);
    cudaFree(eng->d_logits); cudaFree(eng->d_argmax); cudaFree(eng->d_embed_row);
    cudaFree(eng->d_probe_targets); cudaFree(eng->d_probe_nll); cudaFreeHost(eng->h_probe_nll);
    cudaFree(eng->d_h_moe); cudaFree(eng->d_cpu_out);
    cudaFree(eng->d_hi_last); cudaFree(eng->d_hi_main_prev);
    cudaFree(eng->d_mtp_emb_f32); cudaFree(eng->d_mtp_enorm); cudaFree(eng->d_mtp_hnorm);
    cudaFree(eng->d_mtp_eproj); cudaFree(eng->d_mtp_hproj); cudaFree(eng->d_mtp_hi);
    cudaFreeHost(eng->h_rlogits); cudaFreeHost(eng->h_xn); cudaFreeHost(eng->h_cpu_out);
    cudaFreeHost(eng->h_ple_emb); cudaFreeHost(eng->h_argmax); cudaFreeHost(eng->h_embed_row);
    cudaEventDestroy(eng->router_ready); cudaEventDestroy(eng->xn_ready);
    cudaStreamDestroy(eng->compute_stream);
    free(eng);
}

}  // extern "C"
