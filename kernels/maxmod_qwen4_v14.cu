/*
 * libmaxmod_qwen4_v14.so: Sub-5GB VRAM 3-Tier Progressive INT5/Plane-A + Elastic Routing
 *                         + MEP Sidecar + Async NVMe Prefetch Engine for Qwen4-35B-A3B (55B Total w/ 20.5B PLE).
 *
 * Compile:
 *   /home/ruti/miniconda3/envs/cosmos-predict2/bin/nvcc -ccbin /usr/bin/g++ -O3 -arch=sm_86 \
 *       -shared -Xcompiler -fPIC -o libmaxmod_qwen4_v14.so maxmod_qwen4_v14.cu cpu_moe_avx2_v14.o -lpthread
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
void cpu_moe_pool_pread_batch(
    void *handle, int fd, uint8_t **dsts, const uint64_t *offs, const size_t *lens, int n
);
void cpu_repack_prog_to_soa_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa);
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

#include "maxmod_qwen4_v14_kernels.cuh"

__global__ void vec_add_inplace_kernel(float *__restrict__ dst, const float *__restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += src[i];
}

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
    // Caches
    float *conv_state, *rec_state;
    __nv_bfloat16 *kv_k, *kv_v;
} q4_layer_t;

typedef struct {
    int enabled;
    int core_k;
    float bias_t2[40];
    float bias_t3[40];
    float margin_t2[40];
    float margin_t3[40];
    float drop_t3_w_thresh[40];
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
    float *cos_all_gpu, *sin_all_gpu;

    // Layer 1 PLE weights & state
    const int8_t *ple_key_q, *ple_val_q;
    const __half *ple_key_s, *ple_val_s;
    const __nv_bfloat16 *ple_norm_k, *ple_norm_q, *ple_norm_conv, *ple_conv_w;
    float *ple_conv_ring;
    int ple_fds[2];
    int64_t ple_mult[3], ple_offsets[16], ple_vocabs[16];
    int64_t ple_rows_per_shard, ple_eos_id;
    int64_t tok_hist[3];
    int seg_len;

    // Scratchpads
    float *d_hi, *d_hi_norm, *d_hc_mid, *d_hc_up, *d_inj;
    float *d_xn, *d_block_out;
    float *d_qkv, *d_qkv_conv, *d_z, *d_a, *d_b, *d_attn_core;
    float *d_fa_q, *d_fa_k, *d_fa_v;
    float *d_sh_h, *d_sh_out, *d_sh_logit;
    float *d_ple_emb, *d_ple_k, *d_ple_kn, *d_ple_qn, *d_ple_val, *d_ple_gv, *d_ple_gvn;
    float *d_logits;
    int *d_argmax;

    // MoE INT5 GPU scratch
    ActQ8Gpu q8_x, q8_h;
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
    int vram_slot_of[40][256];

    uint8_t *ram_int5_pool;
    int ram_int5_slots;
    int ram_int5_slot_of[40][256];

    uint8_t *ram_q4hi_pool;
    int ram_q4hi_slots;
    int ram_q4hi_slot_of[40][256];

    uint8_t *nvme_scratch[8];
    void *cpu_pool;

    // Elastic Routing & SSD Simulator
    tier_routing_cfg_t tier_cfg;
    double sim_nvme_bw_gbps;
    double sim_nvme_lat_us;

    // MEP Sidecar & Async Prefetcher
    mep_sidecar_t mep;
    void *nvme_pf;
    int mep_pf_enabled;
    int mep_pf_k;
    int mep_pf_plane_a_only;
    float mep_pf_min_prob;
    float mep_pf_auto_miss_thresh;
    float mep_miss_ema;
    int mep_prev_tok;

    // Trace capture
    int trace_enabled;
    int trace_cap;
    int trace_len;
    int32_t *trace_toks;
    uint8_t *trace_eids;  // [trace_cap, 40, 8]
    uint16_t *trace_wts;  // [trace_cap, 40, 8] fp16

    // Telemetry
    uint64_t stat_tokens;
    uint64_t stat_gpu_hits, stat_ram_int5_hits, stat_ram_q4_hits, stat_nvme_misses, stat_pf_hits;
    uint64_t stat_t2_swaps, stat_t3_swaps, stat_t3_drops;
    double stat_nvme_ms, stat_cpu_ms, stat_ple_ms, stat_mep_ms, stat_total_ms;
} q4_v14_t;

/* ============================================================================
 * Host Helpers (PLE, HC, Tier-Aware Router, MEP)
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

static double ple_lookup_token(q4_v14_t *eng, int token_id, int disable_ple) {
    uint64_t t0 = now_ns();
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
    if (disable_ple || eng->ple_fds[0] < 0) {
        memset(eng->h_ple_emb, 0, eng->D * sizeof(float));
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
        uint16_t sbits;
        memcpy(&sbits, row_buf + 128, 2);
        float sc = fp16_bits_to_f32(sbits);
        const int8_t *q = (const int8_t *)row_buf;
        float *dst = eng->h_ple_emb + head * 128;
        for (int j = 0; j < 128; j++) dst[j] = (float)q[j] * sc;
    }
    return (double)(now_ns() - t0) / 1e6;
}

static inline void run_hc_mix(q4_v14_t *eng, const hc_ptrs_t *hc, float *out_2048, int compute_inj) {
    cudaStream_t cs = eng->compute_stream;
    grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_hi, hc->hc_norm, eng->d_hi_norm, eng->eps);
    int8_gemv_kernel<false><<<256 / 4, 128, 0, cs>>>(hc->down_q, hc->down_s, eng->d_hi_norm, eng->d_hc_mid, 256, 8192);
    hc_silu_div4_kernel<<<1, 256, 0, cs>>>(eng->d_hc_mid, 256);
    int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(hc->up_q, hc->up_s, eng->d_hc_mid, eng->d_hc_up, 8192, 256);
    hc_mix_reduce_kernel<<<2048 / 256, 256, 0, cs>>>(eng->d_hc_up, eng->d_hi_norm, out_2048, 2048);
    if (compute_inj && hc->inj_w) {
        bf16_gemv_kernel<<<4, 32, 0, cs>>>(hc->inj_w, eng->d_hi_norm, eng->d_inj, 4, 8192);
    }
}

static inline int expert_tier_of(const q4_v14_t *eng, int l, int e) {
    if (eng->vram_slot_of[l][e] >= 0) return 0;
    if (eng->ram_int5_slot_of[l][e] >= 0 || eng->ram_q4hi_slot_of[l][e] >= 0) return 1;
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

static int host_topk_softmax_tier_aware(
    q4_v14_t *eng, int l, const float *logits, int E, int k_select, int *out_ids, float *out_w
) {
    const tier_routing_cfg_t *cfg = &eng->tier_cfg;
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

    for (int k = core_k; k < k_select; k++) {
        int e_orig = raw_i[k];
        if (picked[e_orig]) {
            float bv = -1e30f; int bi = -1;
            for (int c = 0; c < E; c++) if (!picked[c] && logits[c] > bv) { bv = logits[c]; bi = c; }
            e_orig = bi;
        }
        float z_orig = logits[e_orig];
        int t_orig = expert_tier_of(eng, l, e_orig);
        int best_e = e_orig;

        if (t_orig > 0) {
            float pen_orig = (t_orig == 1) ? b2 : b3;
            float max_m    = (t_orig == 1) ? m2 : m3;
            float best_sc  = z_orig - pen_orig;
            if (max_m > 0.0f && pen_orig > 0.0f) {
                for (int c = 0; c < E; c++) {
                    if (picked[c]) continue;
                    int tc = expert_tier_of(eng, l, c);
                    if (tc >= t_orig) continue;
                    float zc = logits[c];
                    if (z_orig - zc > max_m) continue;
                    float pen_c = (tc == 0) ? 0.0f : b2;
                    float sc = zc - pen_c;
                    if (sc > best_sc) { best_sc = sc; best_e = c; }
                }
            }
            if (best_e != e_orig) {
                if (t_orig == 2) eng->stat_t3_swaps++;
                else eng->stat_t2_swaps++;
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
            if (k >= core_k && expert_tier_of(eng, l, e) == 2 && out_w[k] < d_thr) {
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

static void run_mep_micro_prefetch(q4_v14_t *eng, int token_id) {
    if (!eng->mep.loaded || !eng->mep_pf_enabled || !eng->nvme_pf || eng->mep_pf_k <= 0) return;
    if (eng->mep_pf_auto_miss_thresh > 0.0f && eng->stat_tokens >= 8 && eng->mep_miss_ema < eng->mep_pf_auto_miss_thresh) {
        return;
    }
    uint64_t t0 = now_ns();
    cudaStream_t cs = eng->compute_stream;
    const mep_head_t *hd = &eng->mep.micro;

    CUDA_CHECK(cudaMemcpyAsync(eng->mep.d_emb_cur, eng->d_hi, 2048 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
    if (eng->mep_prev_tok < 0) {
        CUDA_CHECK(cudaMemcpyAsync(eng->mep.d_emb_prev, eng->d_hi, 2048 * sizeof(float), cudaMemcpyDeviceToDevice, cs));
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
    eng->mep_prev_tok = token_id;

    // Select top-K cold (Tier-3) experts with l >= 3 and logit >= min_logit
    int K = eng->mep_pf_k;
    if (K > 64) K = 64;
    float min_p = eng->mep_pf_min_prob;
    float min_logit = (min_p > 1e-6f && min_p < 0.999999f) ? logf(min_p / (1.0f - min_p)) : -1e30f;

    float best_v[64];
    int best_l[64], best_e[64];
    int n_sel = 0;
    for (int l = 3; l < eng->n_layers; l++) {
        const float *row = eng->mep.h_logits + l * 256;
        for (int e = 0; e < 256; e++) {
            if (expert_tier_of(eng, l, e) != 2) continue;
            float v = row[e];
            if (v < min_logit) continue;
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
    if (n_sel > 0) {
        // Sort by ascending layer index so earlier layers are fetched first!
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
    q4_v14_t *eng = (q4_v14_t *)calloc(1, sizeof(q4_v14_t));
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

    CUDA_CHECK(cudaMalloc(&eng->d_hi, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hi_norm, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hc_mid, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_hc_up, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_inj, 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_xn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_block_out, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_qkv_conv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_z, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_a, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_b, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_attn_core, 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_q, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_k, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_fa_v, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_h, 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_out, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_sh_logit, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_emb, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_k, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_kn, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_qn, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_val, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_gv, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_ple_gvn, 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->ple_conv_ring, 8192 * 10 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_logits, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_argmax, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&eng->d_embed_row, D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&eng->d_h_moe, 8 * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_cpu_out, D * sizeof(float)));

    alloc_act_q8(&eng->q8_x, 1, D);
    alloc_act_q8(&eng->q8_h, 8, 512);

    CUDA_CHECK(cudaHostAlloc(&eng->h_rlogits, 256 * sizeof(float), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&eng->d_mapped_rlogits, eng->h_rlogits, 0));
    CUDA_CHECK(cudaHostAlloc(&eng->h_xn, D * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_cpu_out, D * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_ple_emb, D * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_argmax, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&eng->h_embed_row, D * sizeof(__nv_bfloat16), cudaHostAllocDefault));

    // Allocate 3-tier pools
    for (int l = 0; l < 40; l++)
        for (int e = 0; e < 256; e++) {
            eng->vram_slot_of[l][e] = -1;
            eng->ram_int5_slot_of[l][e] = -1;
            eng->ram_q4hi_slot_of[l][e] = -1;
        }

    eng->vram_slots = vram_slots;
    if (vram_slots > 0) CUDA_CHECK(cudaMalloc(&eng->vram_pool, (size_t)vram_slots * INT5_EXP_BYTES));
    eng->ram_int5_slots = ram_int5_slots;
    if (ram_int5_slots > 0) {
        if (posix_memalign((void **)&eng->ram_int5_pool, 64, (size_t)ram_int5_slots * INT5_EXP_BYTES) != 0) return NULL;
    }
    eng->ram_q4hi_slots = ram_q4hi_slots;
    if (ram_q4hi_slots > 0) {
        if (posix_memalign((void **)&eng->ram_q4hi_pool, 64, (size_t)ram_q4hi_slots * INT4_EXP_BYTES) != 0) return NULL;
    }
    for (int i = 0; i < 8; i++) {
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
    q4_v14_t *eng = (q4_v14_t *)handle;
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

void q4_v14_load_tiers(
    void *handle,
    const int *vram_l, const int *vram_e, int n_vram,
    const int *ram5_l, const int *ram5_e, int n_ram5,
    const int *ram4_l, const int *ram4_e, int n_ram4
) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    for (int l = 0; l < 40; l++)
        for (int e = 0; e < 256; e++) {
            eng->vram_slot_of[l][e] = -1;
            eng->ram_int5_slot_of[l][e] = -1;
            eng->ram_q4hi_slot_of[l][e] = -1;
        }
    uint8_t *tmp_prog = NULL, *tmp_soa = NULL;
    if (posix_memalign((void **)&tmp_prog, 4096, INT5_EXP_BYTES) != 0) exit(1);
    if (posix_memalign((void **)&tmp_soa, 4096, INT5_EXP_BYTES) != 0) exit(1);

    int nv = (n_vram < eng->vram_slots) ? n_vram : eng->vram_slots;
    for (int i = 0; i < nv; i++) {
        int l = vram_l[i], e = vram_e[i];
        off_t off = ((off_t)l * 256 + e) * (off_t)INT5_EXP_BYTES;
        if (pread(eng->experts_fd, tmp_prog, INT5_EXP_BYTES, off) != (ssize_t)INT5_EXP_BYTES) exit(1);
        cpu_repack_prog_to_soa_parallel(eng->cpu_pool, tmp_prog, tmp_soa);
        CUDA_CHECK(cudaMemcpy(eng->vram_pool + (size_t)i * INT5_EXP_BYTES, tmp_soa, INT5_EXP_BYTES, cudaMemcpyHostToDevice));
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

void q4_v14_set_nvme_sim(void *handle, double bw_gbps, double lat_us) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    eng->sim_nvme_bw_gbps = bw_gbps;
    eng->sim_nvme_lat_us = lat_us;
    if (eng->nvme_pf) nvme_pf_set_sim(eng->nvme_pf, bw_gbps, lat_us);
}

void q4_v14_set_tier_routing(
    void *handle, int enabled, int core_k,
    float bias_t2, float bias_t3, float margin_t2, float margin_t3,
    float drop_t3_w_thresh, float cold_q4_thresh, int force_plane_a
) {
    q4_v14_t *eng = (q4_v14_t *)handle;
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
    q4_v14_t *eng = (q4_v14_t *)handle;
    eng->tier_cfg.enabled = enabled;
    eng->tier_cfg.core_k = core_k;
    eng->tier_cfg.cold_q4_thresh = cold_q4_thresh;
    eng->tier_cfg.force_plane_a = force_plane_a;
    memcpy(eng->tier_cfg.bias_t2, bias_t2, 40 * sizeof(float));
    memcpy(eng->tier_cfg.bias_t3, bias_t3, 40 * sizeof(float));
    memcpy(eng->tier_cfg.margin_t2, margin_t2, 40 * sizeof(float));
    memcpy(eng->tier_cfg.margin_t3, margin_t3, 40 * sizeof(float));
    memcpy(eng->tier_cfg.drop_t3_w_thresh, drop_t3_w_thresh, 40 * sizeof(float));
}

int q4_v14_load_mep_sidecar(void *handle, const char *path) {
    q4_v14_t *eng = (q4_v14_t *)handle;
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
    q4_v14_t *eng = (q4_v14_t *)handle;
    eng->mep_pf_enabled = enabled;
    eng->mep_pf_k = k;
    eng->mep_pf_min_prob = min_prob;
    eng->mep_pf_auto_miss_thresh = auto_miss_thresh;
}

void q4_v14_set_trace_capture(void *handle, int enabled, int32_t *toks, uint8_t *eids, uint16_t *wts, int cap) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    eng->trace_enabled = enabled;
    eng->trace_toks = toks;
    eng->trace_eids = eids;
    eng->trace_wts = wts;
    eng->trace_cap = cap;
    eng->trace_len = 0;
}

int q4_v14_get_trace_len(void *handle) {
    return ((q4_v14_t *)handle)->trace_len;
}

void q4_v14_reset(void *handle) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    cudaStream_t cs = eng->compute_stream;
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (!lp->is_full_attn) {
            CUDA_CHECK(cudaMemsetAsync(lp->conv_state, 0, 8192 * 4 * sizeof(float), cs));
            CUDA_CHECK(cudaMemsetAsync(lp->rec_state, 0, 32 * 128 * 128 * sizeof(float), cs));
        }
    }
    CUDA_CHECK(cudaMemsetAsync(eng->ple_conv_ring, 0, 8192 * 10 * sizeof(float), cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->pos = 0;
    eng->seg_len = 0;
    eng->tok_hist[0] = eng->ple_eos_id; eng->tok_hist[1] = eng->ple_eos_id; eng->tok_hist[2] = eng->ple_eos_id;
    eng->mep_prev_tok = -1;
}

void q4_v14_reset_stats(void *handle) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    eng->stat_tokens = 0;
    eng->stat_gpu_hits = eng->stat_ram_int5_hits = eng->stat_ram_q4_hits = eng->stat_nvme_misses = eng->stat_pf_hits = 0;
    eng->stat_t2_swaps = eng->stat_t3_swaps = eng->stat_t3_drops = 0;
    eng->stat_nvme_ms = eng->stat_cpu_ms = eng->stat_ple_ms = eng->stat_mep_ms = eng->stat_total_ms = 0.0;
    eng->mep_miss_ema = 0.10f;
}

void q4_v14_get_stats(void *handle, uint64_t *u64_out, double *f64_out) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    u64_out[0] = eng->stat_tokens;
    u64_out[1] = eng->stat_gpu_hits;
    u64_out[2] = eng->stat_ram_int5_hits;
    u64_out[3] = eng->stat_ram_q4_hits;
    u64_out[4] = eng->stat_nvme_misses;
    u64_out[5] = eng->stat_pf_hits;
    u64_out[6] = eng->stat_t2_swaps;
    u64_out[7] = eng->stat_t3_swaps;
    u64_out[8] = eng->stat_t3_drops;
    f64_out[0] = eng->stat_nvme_ms;
    f64_out[1] = eng->stat_cpu_ms;
    f64_out[2] = eng->stat_ple_ms;
    f64_out[3] = eng->stat_mep_ms;
    f64_out[4] = eng->stat_total_ms;
}

int q4_v14_step_token(void *handle, int token_id, int compute_logits, int disable_ple) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    uint64_t tok_t0 = now_ns();
    cudaStream_t cs = eng->compute_stream;
    int D = eng->D, pos = eng->pos;

    if (pread(eng->embed_fd, eng->h_embed_row, D * 2, (off_t)token_id * (off_t)(D * 2)) != D * 2) exit(1);
    double ple_ms = ple_lookup_token(eng, token_id, disable_ple);
    eng->stat_ple_ms += ple_ms;

    CUDA_CHECK(cudaMemcpyAsync(eng->d_embed_row, eng->h_embed_row, D * 2, cudaMemcpyHostToDevice, cs));
    init_hyper_state_kernel<<<D / 256, 256, 0, cs>>>(eng->d_embed_row, eng->d_hi, D);
    if (!disable_ple && eng->ple_fds[0] >= 0) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb, D * sizeof(float), cudaMemcpyHostToDevice, cs));
    }

    // MEP-Micro async NVMe prefetch for layers 3..39
    run_mep_micro_prefetch(eng, token_id);

    int trace_idx = -1;
    if (eng->trace_enabled && eng->trace_len < eng->trace_cap) {
        trace_idx = eng->trace_len++;
        eng->trace_toks[trace_idx] = token_id;
    }

    int tok_nvme_misses = 0;
    for (int l = 0; l < eng->n_layers; l++) {
        q4_layer_t *lp = &eng->layers[l];
        if (eng->nvme_pf) nvme_pf_begin_layer(eng->nvme_pf);

        if (l == 1 && !disable_ple && eng->ple_fds[0] >= 0) {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(eng->ple_key_q, eng->ple_key_s, eng->d_ple_emb, eng->d_ple_k, 8192, D);
            int8_gemv_kernel<false><<<D / 4,    128, 0, cs>>>(eng->ple_val_q, eng->ple_val_s, eng->d_ple_emb, eng->d_ple_val, D, D);
            grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_ple_k, eng->ple_norm_k, eng->d_ple_kn, eng->eps);
            grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_hi,    eng->ple_norm_q, eng->d_ple_qn, eng->eps);
            ple_gate_value_kernel<<<4, 256, 0, cs>>>(eng->d_ple_kn, eng->d_ple_qn, eng->d_ple_val, eng->d_ple_gv);
            grouped_rms_norm_8192_kernel<<<4, 256, 0, cs>>>(eng->d_ple_gv, eng->ple_norm_conv, eng->d_ple_gvn, eng->eps);
            ple_dilated_conv1d_add_kernel<<<8192 / 256, 256, 0, cs>>>(eng->ple_conv_ring, eng->ple_conv_w, eng->d_ple_gvn, eng->d_ple_gv, eng->d_hi);
        }

        // A. Attention HC -> Token Mixer -> HC Inject
        run_hc_mix(eng, &lp->attn_hc, eng->d_xn, 1);
        if (!lp->is_full_attn) {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->la_qkv_q, lp->la_qkv_s, eng->d_xn, eng->d_qkv, 8192, D);
            int8_gemv_kernel<false><<<4096 / 4, 128, 0, cs>>>(lp->la_z_q,   lp->la_z_s,   eng->d_xn, eng->d_z,   4096, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_a_w, eng->d_xn, eng->d_a, 32, D);
            bf16_gemv_kernel<<<32, 32, 0, cs>>>(lp->la_b_w, eng->d_xn, eng->d_b, 32, D);
            causal_conv1d_silu_kernel<<<8192 / 256, 256, 0, cs>>>(lp->conv_state, lp->la_conv_w, eng->d_qkv, eng->d_qkv_conv);
            deltanet_step_qwen4_kernel<<<32, 128, 0, cs>>>(eng->d_qkv_conv, eng->d_z, eng->d_a, eng->d_b, lp->la_A_log, lp->la_dt_bias, lp->la_norm_w, lp->rec_state, eng->d_attn_core, eng->eps);
            int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->la_out_q, lp->la_out_s, eng->d_attn_core, eng->d_block_out, D, 4096);
        } else {
            int8_gemv_kernel<false><<<8192 / 4, 128, 0, cs>>>(lp->fa_q_q, lp->fa_q_s, eng->d_xn, eng->d_fa_q, 8192, D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_k_q, lp->fa_k_s, eng->d_xn, eng->d_fa_k, 512,  D);
            int8_gemv_kernel<false><<<512 / 4,  128, 0, cs>>>(lp->fa_v_q, lp->fa_v_s, eng->d_xn, eng->d_fa_v, 512,  D);
            const float *cos_p = eng->cos_all_gpu + pos * 64, *sin_p = eng->sin_all_gpu + pos * 64;
            update_kv_cache_kernel<<<2, 256, 0, cs>>>(eng->d_fa_k, eng->d_fa_v, lp->fa_k_norm, cos_p, sin_p, lp->kv_k, lp->kv_v, pos, eng->max_seq, eng->eps);
            full_attn_decode_kernel<<<16, 256, 0, cs>>>(eng->d_fa_q, lp->fa_q_norm, cos_p, sin_p, lp->kv_k, lp->kv_v, eng->d_attn_core, pos + 1, eng->max_seq, eng->eps);
            int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->fa_o_q, lp->fa_o_s, eng->d_attn_core, eng->d_block_out, D, 4096);
        }
        hc_inject_add_kernel<<<D / 256, 256, 0, cs>>>(eng->d_hi, eng->d_block_out, eng->d_inj, D);

        // B. MLP HC -> Router + Shared Expert + Quantize x
        run_hc_mix(eng, &lp->mlp_hc, eng->d_xn, 1);
        bf16_gemv_kernel<<<256, 32, 0, cs>>>(lp->router_w, eng->d_xn, eng->d_mapped_rlogits, 256, D);
        CUDA_CHECK(cudaEventRecord(eng->router_ready, cs));
        CUDA_CHECK(cudaMemcpyAsync(eng->h_xn, eng->d_xn, D * sizeof(float), cudaMemcpyDeviceToHost, cs));
        CUDA_CHECK(cudaEventRecord(eng->xn_ready, cs));

        int8_swiglu_gemv_kernel<<<512 / 2, 64, 0, cs>>>(lp->sh_g_q, lp->sh_g_s, lp->sh_u_q, lp->sh_u_s, eng->d_xn, eng->d_sh_h, 512, D);
        int8_gemv_kernel<false><<<D / 4, 128, 0, cs>>>(lp->sh_d_q, lp->sh_d_s, eng->d_sh_h, eng->d_sh_out, D, 512);
        bf16_gemv_kernel<<<1, 32, 0, cs>>>(lp->sh_gate_w, eng->d_xn, eng->d_sh_logit, 1, D);
        quantize_f32_to_q8_g32_kernel<<<D / 32, 32, 0, cs>>>(
            eng->d_xn, D, eng->q8_x.q, eng->q8_x.sc, eng->q8_x.sc_2,
            eng->q8_x.sum15, eng->q8_x.sum145, eng->q8_x.sum8
        );
        CUDA_CHECK(cudaMemsetAsync(eng->d_block_out, 0, D * sizeof(float), cs));

        CUDA_CHECK(cudaEventSynchronize(eng->router_ready));

        int cur_ids[8];
        float cur_w[8];
        int k_act = host_topk_softmax_tier_aware(eng, l, eng->h_rlogits, 256, 8, cur_ids, cur_w);

        if (trace_idx >= 0) {
            uint8_t *te = eng->trace_eids + ((size_t)trace_idx * 40 + l) * 8;
            uint16_t *tw = eng->trace_wts + ((size_t)trace_idx * 40 + l) * 8;
            for (int k = 0; k < 8; k++) {
                te[k] = (k < k_act) ? (uint8_t)cur_ids[k] : 0;
                __half hv = __float2half(k < k_act ? cur_w[k] : 0.0f);
                memcpy(&tw[k], &hv, 2);
            }
        }

        // Partition into GPU (VRAM) vs CPU (RAM / NVMe)
        MoeBatchDesc gpu_desc;
        memset(&gpu_desc, 0, sizeof(gpu_desc));
        gpu_desc.B = 1;

        const uint8_t *cpu_ptrs[8];
        uint8_t cpu_mask[8], cpu_q4[8];
        float cpu_w[8 * 4];
        memset(cpu_w, 0, sizeof(cpu_w));
        int U_cpu = 0;

        uint8_t *pread_dsts[8];
        uint64_t pread_offs[8];
        size_t pread_lens[8];
        int n_pread = 0;
        uint64_t fg_bytes = 0;

        for (int k = 0; k < k_act; k++) {
            int e = cur_ids[k];
            float w = cur_w[k];
            int vs = eng->vram_slot_of[l][e];
            if (vs >= 0) {
                int u = gpu_desc.U++;
                gpu_desc.ptrs[u] = eng->vram_pool + (size_t)vs * INT5_EXP_BYTES;
                gpu_desc.tok_mask[u] = 1u;
                gpu_desc.tok_w[u][0] = w;
                eng->stat_gpu_hits++;
            } else if (eng->ram_int5_slot_of[l][e] >= 0) {
                int rs = eng->ram_int5_slot_of[l][e];
                cpu_ptrs[U_cpu] = eng->ram_int5_pool + (size_t)rs * INT5_EXP_BYTES;
                cpu_mask[U_cpu] = 1u;
                cpu_q4[U_cpu] = 0;
                cpu_w[U_cpu * 4 + 0] = w;
                U_cpu++;
                eng->stat_ram_int5_hits++;
            } else if (eng->ram_q4hi_slot_of[l][e] >= 0) {
                int rs = eng->ram_q4hi_slot_of[l][e];
                cpu_ptrs[U_cpu] = eng->ram_q4hi_pool + (size_t)rs * INT4_EXP_BYTES;
                cpu_mask[U_cpu] = 1u;
                cpu_q4[U_cpu] = 1;
                cpu_w[U_cpu * 4 + 0] = w;
                U_cpu++;
                eng->stat_ram_q4_hits++;
            } else {
                int use_q4 = (eng->tier_cfg.force_plane_a || w < eng->tier_cfg.cold_q4_thresh) ? 1 : 0;
                int pf_is_q4 = 0;
                uint64_t pf_wait_ns = 0;
                const uint8_t *pf_ptr = eng->nvme_pf
                    ? nvme_pf_lookup_or_wait(eng->nvme_pf, l, e, !use_q4, &pf_is_q4, &pf_wait_ns)
                    : NULL;
                if (pf_ptr) {
                    cpu_ptrs[U_cpu] = pf_ptr;
                    cpu_mask[U_cpu] = 1u;
                    cpu_q4[U_cpu] = (uint8_t)pf_is_q4;
                    cpu_w[U_cpu * 4 + 0] = w;
                    U_cpu++;
                    eng->stat_pf_hits++;
                    eng->stat_nvme_ms += (double)pf_wait_ns / 1e6;
                    tok_nvme_misses++;
                } else {
                    size_t len = use_q4 ? INT4_EXP_BYTES : INT5_EXP_BYTES;
                    uint8_t *dst = eng->nvme_scratch[n_pread];
                    pread_dsts[n_pread] = dst;
                    pread_offs[n_pread] = ((uint64_t)l * 256ULL + (uint64_t)e) * (uint64_t)INT5_EXP_BYTES;
                    pread_lens[n_pread] = len;
                    n_pread++;
                    fg_bytes += len;
                    cpu_ptrs[U_cpu] = dst;
                    cpu_mask[U_cpu] = 1u;
                    cpu_q4[U_cpu] = (uint8_t)use_q4;
                    cpu_w[U_cpu * 4 + 0] = w;
                    U_cpu++;
                    eng->stat_nvme_misses++;
                    tok_nvme_misses++;
                }
            }
        }

        // Launch GPU VRAM experts immediately (overlaps with CPU/NVMe!)
        if (gpu_desc.U > 0) {
            dim3 g_gu(512 / 4, gpu_desc.U);
            int5_moe_gate_up_dp4a_kernel<<<g_gu, 128, 0, cs>>>(
                gpu_desc, eng->q8_x.q, eng->q8_x.sc, eng->q8_x.sum15, eng->d_h_moe
            );
            quantize_f32_to_q8_g32_kernel<<<dim3(512 >> 5, gpu_desc.U), 32, 0, cs>>>(
                eng->d_h_moe, 512, eng->q8_h.q, eng->q8_h.sc, eng->q8_h.sc_2,
                eng->q8_h.sum15, eng->q8_h.sum145, eng->q8_h.sum8
            );
            int5_moe_down_dp4a_kernel<<<2048 / 8, 128, 0, cs>>>(
                gpu_desc, eng->q8_h.q, eng->q8_h.sc, eng->q8_h.sum15, eng->d_block_out
            );
        }

        // Foreground NVMe reads + CPU AVX2 MoE
        if (n_pread > 0) {
            uint64_t nt0 = now_ns();
            cpu_moe_pool_pread_batch(eng->cpu_pool, eng->experts_fd, pread_dsts, pread_offs, pread_lens, n_pread);
            if (eng->sim_nvme_bw_gbps > 0.0 && eng->nvme_pf) {
                nvme_pf_pace_fg(eng->nvme_pf, fg_bytes, nt0);
            }
            eng->stat_nvme_ms += (double)(now_ns() - nt0) / 1e6;
        }
        if (U_cpu > 0) {
            CUDA_CHECK(cudaEventSynchronize(eng->xn_ready));
            uint64_t ct0 = now_ns();
            cpu_moe_pool_run_prog(eng->cpu_pool, cpu_ptrs, cpu_mask, cpu_w, cpu_q4, U_cpu, 1, eng->h_xn, eng->h_cpu_out);
            eng->stat_cpu_ms += (double)(now_ns() - ct0) / 1e6;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_cpu_out, eng->h_cpu_out, D * sizeof(float), cudaMemcpyHostToDevice, cs));
            vec_add_inplace_kernel<<<D / 256, 256, 0, cs>>>(eng->d_block_out, eng->d_cpu_out, D);
        }

        gated_add_to_mlp_out_kernel<<<D / 256, 256, 0, cs>>>(eng->d_block_out, eng->d_sh_out, eng->d_sh_logit, D);
        hc_inject_add_kernel<<<D / 256, 256, 0, cs>>>(eng->d_hi, eng->d_block_out, eng->d_inj, D);
    }

    float miss_rate = (float)tok_nvme_misses / 320.0f;
    eng->mep_miss_ema = 0.85f * eng->mep_miss_ema + 0.15f * miss_rate;
    eng->pos++;
    eng->stat_tokens++;

    if (!compute_logits) {
        CUDA_CHECK(cudaStreamSynchronize(cs));
        eng->stat_total_ms += (double)(now_ns() - tok_t0) / 1e6;
        return -1;
    }

    run_hc_mix(eng, &eng->final_mixer, eng->d_xn, 0);
    int8_gemv_kernel<false><<<(eng->V + 3) / 4, 128, 0, cs>>>(eng->lm_head_q, eng->lm_head_s, eng->d_xn, eng->d_logits, eng->V, D);
    argmax_kernel<<<1, 256, 0, cs>>>(eng->d_logits, eng->V, eng->d_argmax);
    CUDA_CHECK(cudaMemcpyAsync(eng->h_argmax, eng->d_argmax, sizeof(int), cudaMemcpyDeviceToHost, cs));
    CUDA_CHECK(cudaStreamSynchronize(cs));
    eng->stat_total_ms += (double)(now_ns() - tok_t0) / 1e6;
    return *eng->h_argmax;
}

void q4_v14_copy_logits(void *handle, float *host_dst) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    CUDA_CHECK(cudaMemcpy(host_dst, eng->d_logits, (size_t)eng->V * sizeof(float), cudaMemcpyDeviceToHost));
}

void q4_v14_destroy(void *handle) {
    q4_v14_t *eng = (q4_v14_t *)handle;
    if (!eng) return;
    if (eng->nvme_pf) nvme_pf_destroy(eng->nvme_pf);
    if (eng->cpu_pool) cpu_moe_pool_destroy(eng->cpu_pool);
    close(eng->experts_fd);
    close(eng->embed_fd);
    if (eng->ple_fds[0] >= 0) close(eng->ple_fds[0]);
    if (eng->ple_fds[1] >= 0) close(eng->ple_fds[1]);
    for (int l = 0; l < eng->n_layers; l++) {
        if (eng->layers[l].conv_state) cudaFree(eng->layers[l].conv_state);
        if (eng->layers[l].rec_state) cudaFree(eng->layers[l].rec_state);
        if (eng->layers[l].kv_k) cudaFree(eng->layers[l].kv_k);
        if (eng->layers[l].kv_v) cudaFree(eng->layers[l].kv_v);
    }
    if (eng->vram_pool) cudaFree(eng->vram_pool);
    if (eng->ram_int5_pool) free(eng->ram_int5_pool);
    if (eng->ram_q4hi_pool) free(eng->ram_q4hi_pool);
    for (int i = 0; i < 8; i++) if (eng->nvme_scratch[i]) free(eng->nvme_scratch[i]);
    free_act_q8(&eng->q8_x);
    free_act_q8(&eng->q8_h);
    cudaFree(eng->d_h_moe); cudaFree(eng->d_cpu_out);
    cudaFreeHost(eng->h_rlogits); cudaFreeHost(eng->h_xn); cudaFreeHost(eng->h_cpu_out);
    cudaFreeHost(eng->h_ple_emb); cudaFreeHost(eng->h_argmax); cudaFreeHost(eng->h_embed_row);
    cudaEventDestroy(eng->router_ready); cudaEventDestroy(eng->xn_ready);
    cudaStreamDestroy(eng->compute_stream);
    free(eng);
}

}  // extern "C"
