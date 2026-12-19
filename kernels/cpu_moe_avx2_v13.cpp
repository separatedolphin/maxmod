/*
 * cpu_moe_avx2_v13.cpp: Persistent 12-Core Pinned AVX2+FMA+F16C CPU Expert Pool
 *   - 2-Plane Progressive Bit-Plane INT5 (BlockQ4_hi + lo1) for decode B<=4
 *   - Expert-Parallel Batched Prefill (P<=64) with zero inter-phase barriers
 *   - Parallel 12-Core NVMe pread() for Tier-3 Low-RAM Cold-Expert Fallback
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static constexpr int CPU_MAX_B = 4;
static constexpr int CPU_MAX_U = 32;
static constexpr int CPU_MAX_PF_B = 256;
static constexpr int CPU_MAX_PF_U = 256;
static constexpr int CPU_MAX_THREADS = 12; // 1 main + up to 11 workers

static constexpr size_t INT5_GU_Q4_OFF = 0;
static constexpr size_t INT5_GU_QH_OFF = 1048576;
static constexpr size_t INT5_GU_SC_OFF = 1310720;
static constexpr size_t INT5_DN_Q4_OFF = 1441792;
static constexpr size_t INT5_DN_QH_OFF = 1966080;
static constexpr size_t INT5_DN_SC_OFF = 2097152;
static constexpr size_t INT5_EXP_BYTES = 2162688;

static constexpr size_t INT4_GU_Q4_OFF = 0;
static constexpr size_t INT4_GU_SC_OFF = 1048576;
static constexpr size_t INT4_DN_Q4_OFF = 1179648;
static constexpr size_t INT4_DN_SC_OFF = 1703936;
static constexpr size_t INT4_EXP_BYTES = 1769472;

struct __attribute__((packed)) BlockQ4 {
    uint8_t  q4[16];
    uint16_t sc;
};
static_assert(sizeof(BlockQ4) == 18, "BlockQ4 must be 18B");

static constexpr size_t PROG_GU_HI4_OFF = 0;
static constexpr size_t PROG_DN_HI4_OFF = 1179648;
static constexpr size_t PROG_GU_LO1_OFF = 1769472;
static constexpr size_t PROG_DN_LO1_OFF = 2031616;
static constexpr size_t FQ4_GU_BYTES    = 1179648;

struct alignas(64) ActQ8 {
    int8_t q[2048];
    float sc[64];
    float sc_2[64];
    float sc_sum15[64];
    float sc_sum145[64];
    float sc_sum8[64];
};

static inline void quantize_group32(const float *xg, int g, ActQ8 &out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 amax = _mm256_setzero_ps();
    for (int k = 0; k < 32; k += 8) {
        amax = _mm256_max_ps(amax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xg + k)));
    }
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(amax), _mm256_extractf128_ps(amax, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    float sc = _mm_cvtss_f32(m) / 127.0f;
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    out.sc[g] = sc;
    out.sc_2[g] = 2.0f * sc;

    __m256 vinv = _mm256_set1_ps(inv);
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 0),  vinv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 8),  vinv));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 16), vinv));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xg + 24), vinv));

    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256((__m256i *)(out.q + g * 32), p8);

    __m256i s = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
    __m128i ss = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0x4E));
    ss = _mm_add_epi32(ss, _mm_shuffle_epi32(ss, 0xB1));
    float s_sc = sc * (float)_mm_cvtsi128_si32(ss);
    out.sc_sum15[g]  = 15.0f * s_sc;
    out.sc_sum145[g] = 14.5f * s_sc;
    out.sc_sum8[g]   =  8.0f * s_sc;
}

static inline void quantize_act_q8(const float *x, int K, ActQ8 &out) {
    int G = K >> 5;
    for (int g = 0; g < G; g++) quantize_group32(x + g * 32, g, out);
}

static inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float fast_silu(float x) { return x / (1.0f + std::exp(-x)); }

static inline __m256i unpack_u4_32(const uint8_t *q4_ptr) {
    __m128i raw = _mm_loadu_si128((const __m128i *)q4_ptr);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(raw, mask0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    __m128i n0 = _mm_unpacklo_epi8(lo, hi);
    __m128i n1 = _mm_unpackhi_epi8(lo, hi);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(n0), n1, 1);
}

static inline __m256i unpack_u5_from_hi4_lo1(const uint8_t *hi4_ptr, uint32_t lo1_bits) {
    __m256i hi4 = unpack_u4_32(hi4_ptr);
    __m256i hi4_x2 = _mm256_add_epi8(hi4, hi4);
    __m256i b = _mm256_set1_epi32((int)lo1_bits);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bm = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128,
        1,2,4,8,16,32,64,(char)-128, 1,2,4,8,16,32,64,(char)-128);
    __m256i lo1 = _mm256_and_si256(
        _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b, shuf), bm), bm),
        _mm256_set1_epi8(1));
    return _mm256_or_si256(hi4_x2, lo1);
}

template <int NB>
static inline void dot_prog5(const BlockQ4 *hi4_row, const uint32_t *lo1_row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u5_from_hi4_lo1(hi4_row[g].q4, lo1_row[g]);
        float wsc = _cvtsh_ss(hi4_row[g].sc);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum15[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

template <int NB>
static inline void dot_prog4hi(const BlockQ4 *hi4_row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u4_32(hi4_row[g].q4);
        float wsc = _cvtsh_ss(hi4_row[g].sc);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc_2[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum145[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

template <int NB>
static inline void dot_q4_mtp(const BlockQ4 *row, int G, const ActQ8 *const *xp, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[NB];
    float bias[NB];
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) { acc[b] = _mm256_setzero_ps(); bias[b] = 0.0f; }
    for (int g = 0; g < G; g++) {
        __m256i u32 = unpack_u4_32(row[g].q4);
        float wsc = _cvtsh_ss(row[g].sc);
        #pragma GCC unroll 4
        for (int b = 0; b < NB; b++) {
            const ActQ8 *xb = xp[b];
            __m256i xq = _mm256_loadu_si256((const __m256i *)(xb->q + g * 32));
            __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xq), ones16);
            acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(wsc * xb->sc[g]), acc[b]);
            bias[b] = std::fmaf(wsc, xb->sc_sum8[g], bias[b]);
        }
    }
    #pragma GCC unroll 4
    for (int b = 0; b < NB; b++) out[b] = hsum256_ps(acc[b]) - bias[b];
}

static inline void dot_prog5_d(const BlockQ4 *h, const uint32_t *l, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_prog5<1>(h, l, G, xp, o);
    else if (nb == 2) dot_prog5<2>(h, l, G, xp, o);
    else if (nb == 3) dot_prog5<3>(h, l, G, xp, o);
    else dot_prog5<4>(h, l, G, xp, o);
}
static inline void dot_prog4hi_d(const BlockQ4 *h, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_prog4hi<1>(h, G, xp, o);
    else if (nb == 2) dot_prog4hi<2>(h, G, xp, o);
    else if (nb == 3) dot_prog4hi<3>(h, G, xp, o);
    else dot_prog4hi<4>(h, G, xp, o);
}
static inline void dot_q4_mtp_d(const BlockQ4 *h, int G, const ActQ8 *const *xp, int nb, float *o) {
    if (nb == 1) dot_q4_mtp<1>(h, G, xp, o);
    else if (nb == 2) dot_q4_mtp<2>(h, G, xp, o);
    else if (nb == 3) dot_q4_mtp<3>(h, G, xp, o);
    else dot_q4_mtp<4>(h, G, xp, o);
}

struct CpuMoePool {
    int n_threads;
    pthread_t threads[24];
    std::atomic<int> stop{0};
    std::atomic<uint64_t> gen{0};
    // mode: 1=decode_prog, 2=decode_mtp_q4, 3=repack_load, 4=repack_promo, 5=repack_hi4, 6=prefill_prog, 7=pread_batch
    std::atomic<int> mode{0};
    std::atomic<int> phase{0};
    std::atomic<int> next_tile{0};
    std::atomic<int> total_tiles{0};
    std::atomic<int> done_threads{0};

    // Decode state (B <= 4)
    const uint8_t *ptrs[CPU_MAX_U];
    uint8_t tok_mask[CPU_MAX_U];
    uint8_t use_q4[CPU_MAX_U];
    float tok_w[CPU_MAX_U][CPU_MAX_B];
    int U, B;
    float *out;
    alignas(64) ActQ8 xq[CPU_MAX_PF_B];
    alignas(64) ActQ8 hq[CPU_MAX_U][CPU_MAX_B];

    // Repack state
    const uint8_t *repack_src;
    uint8_t *repack_dst;
    int repack_n;

    // Batched prefill state (P <= 64, U <= 256)
    const uint8_t **pf_ptrs;
    const int *pf_off;
    const int *pf_cnt;
    const uint8_t *pf_use_q4;
    const int *pf_tok_ids;
    const float *pf_tok_w;
    int pf_U, pf_B;
    float *pf_thread_out[CPU_MAX_THREADS]; // each [CPU_MAX_PF_B * 2048]

    // Parallel NVMe pread state
    int pread_fd;
    uint8_t **pread_dsts;
    const uint64_t *pread_offs;
    const size_t *pread_lens;
    int pread_n;
};

static inline void repack_one_soa_to_prog(const uint8_t *src, uint8_t *dst) {
    auto pack_mat = [](const uint8_t *q4, const uint32_t *qh, const uint16_t *sc,
                       BlockQ4 *hi4_out, uint32_t *lo1_out, int N) {
        for (int i = 0; i < N; i++) {
            const uint8_t *q4g = q4 + (size_t)i * 16;
            uint32_t qhg = qh[i];
            uint32_t lo1 = 0;
            for (int k = 0; k < 16; k++) {
                int j0 = k * 2, j1 = k * 2 + 1;
                uint8_t u0 = (q4g[k] & 0x0F) | (uint8_t)(((qhg >> j0) & 1u) << 4);
                uint8_t u1 = (q4g[k] >> 4)   | (uint8_t)(((qhg >> j1) & 1u) << 4);
                hi4_out[i].q4[k] = (uint8_t)((u0 >> 1) | ((u1 >> 1) << 4));
                lo1 |= ((uint32_t)(u0 & 1u) << j0) | ((uint32_t)(u1 & 1u) << j1);
            }
            hi4_out[i].sc = sc[i];
            lo1_out[i] = lo1;
        }
    };
    pack_mat(src + INT5_GU_Q4_OFF, (const uint32_t *)(src + INT5_GU_QH_OFF), (const uint16_t *)(src + INT5_GU_SC_OFF),
             (BlockQ4 *)(dst + PROG_GU_HI4_OFF), (uint32_t *)(dst + PROG_GU_LO1_OFF), 1024 * 64);
    pack_mat(src + INT5_DN_Q4_OFF, (const uint32_t *)(src + INT5_DN_QH_OFF), (const uint16_t *)(src + INT5_DN_SC_OFF),
             (BlockQ4 *)(dst + PROG_DN_HI4_OFF), (uint32_t *)(dst + PROG_DN_LO1_OFF), 2048 * 16);
}

static inline void unpack_prog_range_to_soa(
    const BlockQ4 *hi4_in, const uint32_t *lo1_in,
    uint8_t *q4_out, uint32_t *qh_out, uint16_t *sc_out, int g0, int g1
) {
    for (int i = g0; i < g1; i++) {
        const uint8_t *h4 = hi4_in[i].q4;
        uint32_t lo1 = lo1_in[i];
        uint32_t qh = 0;
        uint8_t *q4g = q4_out + (size_t)i * 16;
        for (int k = 0; k < 16; k++) {
            int j0 = k * 2, j1 = k * 2 + 1;
            uint8_t u0 = (uint8_t)(((h4[k] & 0x0F) << 1) | ((lo1 >> j0) & 1u));
            uint8_t u1 = (uint8_t)(((h4[k] >> 4)   << 1) | ((lo1 >> j1) & 1u));
            q4g[k] = (uint8_t)((u0 & 0x0F) | ((u1 & 0x0F) << 4));
            qh |= ((uint32_t)(u0 >> 4) << j0) | ((uint32_t)(u1 >> 4) << j1);
        }
        qh_out[i] = qh;
        sc_out[i] = hi4_in[i].sc;
    }
}

static void run_repack_load_worker(CpuMoePool *p) {
    int n = p->repack_n;
    while (true) {
        int e = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (e >= n) break;
        repack_one_soa_to_prog(p->repack_src + (size_t)e * INT5_EXP_BYTES,
                               p->repack_dst + (size_t)e * INT5_EXP_BYTES);
    }
}

static void run_repack_promo_worker(CpuMoePool *p) {
    const uint8_t *src = p->repack_src;
    uint8_t *dst = p->repack_dst;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= 48) break;
        if (t < 32) {
            int g0 = t * 2048, g1 = g0 + 2048;
            unpack_prog_range_to_soa(
                (const BlockQ4 *)(src + PROG_GU_HI4_OFF), (const uint32_t *)(src + PROG_GU_LO1_OFF),
                dst + INT5_GU_Q4_OFF, (uint32_t *)(dst + INT5_GU_QH_OFF), (uint16_t *)(dst + INT5_GU_SC_OFF), g0, g1
            );
        } else {
            int g0 = (t - 32) * 2048, g1 = g0 + 2048;
            unpack_prog_range_to_soa(
                (const BlockQ4 *)(src + PROG_DN_HI4_OFF), (const uint32_t *)(src + PROG_DN_LO1_OFF),
                dst + INT5_DN_Q4_OFF, (uint32_t *)(dst + INT5_DN_QH_OFF), (uint16_t *)(dst + INT5_DN_SC_OFF), g0, g1
            );
        }
    }
}

static void run_repack_hi4_to_soa_q4_worker(CpuMoePool *p) {
    const uint8_t *src = p->repack_src;
    uint8_t *dst = p->repack_dst;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= 48) break;
        if (t < 32) {
            int g0 = t * 2048, g1 = g0 + 2048;
            const BlockQ4 *in = (const BlockQ4 *)(src + PROG_GU_HI4_OFF);
            uint8_t *q4_out = dst + INT4_GU_Q4_OFF;
            uint16_t *sc_out = (uint16_t *)(dst + INT4_GU_SC_OFF);
            for (int i = g0; i < g1; i++) {
                std::memcpy(q4_out + (size_t)i * 16, in[i].q4, 16);
                sc_out[i] = in[i].sc;
            }
        } else {
            int g0 = (t - 32) * 2048, g1 = g0 + 2048;
            const BlockQ4 *in = (const BlockQ4 *)(src + PROG_DN_HI4_OFF);
            uint8_t *q4_out = dst + INT4_DN_Q4_OFF;
            uint16_t *sc_out = (uint16_t *)(dst + INT4_DN_SC_OFF);
            for (int i = g0; i < g1; i++) {
                std::memcpy(q4_out + (size_t)i * 16, in[i].q4, 16);
                sc_out[i] = in[i].sc;
            }
        }
    }
}

static void run_pread_worker(CpuMoePool *p) {
    int n = p->pread_n;
    int fd = p->pread_fd;
    while (true) {
        int i = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (i >= n) break;
        uint8_t *dst = p->pread_dsts[i];
        uint64_t off = p->pread_offs[i];
        size_t want = p->pread_lens[i];
        size_t got = 0;
        while (got < want) {
            ssize_t r = pread(fd, dst + got, want - got, (off_t)(off + got));
            if (r <= 0) { perror("pread tier3 expert"); break; }
            got += (size_t)r;
        }
    }
}

// Expert-parallel batched prefill worker (each thread owns whole cold experts, zero barriers!)
static void run_prefill_worker(CpuMoePool *p, int tid) {
    float *lout = p->pf_thread_out[tid];
    const int P = p->pf_B;
    std::memset(lout, 0, (size_t)P * 2048 * sizeof(float));

    const int U = p->pf_U;
    alignas(64) ActQ8 hq_local[4];
    alignas(32) float htmp[4][32];
    float gtmp[32][4];

    while (true) {
        int u = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (u >= U) break;
        const uint8_t *base = p->pf_ptrs[u];
        int off = p->pf_off[u];
        int cnt = p->pf_cnt[u];
        int use_q4 = p->pf_use_q4 ? p->pf_use_q4[u] : 0;

        const BlockQ4 *gu_hi4 = (const BlockQ4 *)(base + PROG_GU_HI4_OFF);
        const uint32_t *gu_lo1 = (const uint32_t *)(base + PROG_GU_LO1_OFF);
        const BlockQ4 *dn_hi4 = (const BlockQ4 *)(base + PROG_DN_HI4_OFF);
        const uint32_t *dn_lo1 = (const uint32_t *)(base + PROG_DN_LO1_OFF);

        for (int k0 = 0; k0 < cnt; k0 += 4) {
            int nb = (cnt - k0 > 4) ? 4 : (cnt - k0);
            int tids[4];
            float ws[4];
            const ActQ8 *xp[4];
            const ActQ8 *hp[4];
            for (int i = 0; i < nb; i++) {
                tids[i] = p->pf_tok_ids[off + k0 + i];
                ws[i] = p->pf_tok_w[off + k0 + i];
                xp[i] = &p->xq[tids[i]];
                hp[i] = &hq_local[i];
            }
            // Phase 1: Gate+Up -> SwiGLU -> Q8 hq_local[0..nb-1]
            for (int g = 0; g < 16; g++) {
                int r0 = g << 5;
                if (use_q4) {
                    for (int k = 0; k < 32; k++)
                        dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                    for (int k = 0; k < 32; k++) {
                        float uv[4];
                        dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                        for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                    }
                } else {
                    for (int k = 0; k < 32; k++)
                        dot_prog5_d(gu_hi4 + (size_t)(r0 + k) * 64, gu_lo1 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                    for (int k = 0; k < 32; k++) {
                        float uv[4];
                        dot_prog5_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, gu_lo1 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                        for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                    }
                }
                for (int i = 0; i < nb; i++) quantize_group32(htmp[i], g, hq_local[i]);
            }
            // Phase 2: Down -> accumulate into thread-local lout[tids[i]]
            if (use_q4) {
                for (int r = 0; r < 2048; r++) {
                    float dv[4];
                    dot_prog4hi_d(dn_hi4 + (size_t)r * 16, 16, hp, nb, dv);
                    for (int i = 0; i < nb; i++) lout[(size_t)tids[i] * 2048 + r] += dv[i] * ws[i];
                }
            } else {
                for (int r = 0; r < 2048; r++) {
                    float dv[4];
                    dot_prog5_d(dn_hi4 + (size_t)r * 16, dn_lo1 + (size_t)r * 16, 16, hp, nb, dv);
                    for (int i = 0; i < nb; i++) lout[(size_t)tids[i] * 2048 + r] += dv[i] * ws[i];
                }
            }
        }
    }
}

static void run_p1_worker(CpuMoePool *p, int mode) {
    const int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int u = t >> 4;
        int g = t & 15;
        int r0 = g << 5;
        uint8_t mask = p->tok_mask[u];
        int active_b[CPU_MAX_B];
        const ActQ8 *xp[CPU_MAX_B];
        int nb = 0;
        for (int b = 0; b < p->B; b++) {
            if (mask & (1u << b)) { active_b[nb] = b; xp[nb] = &p->xq[b]; nb++; }
        }
        if (nb == 0) continue;

        const uint8_t *base = p->ptrs[u];
        float gtmp[32][CPU_MAX_B];
        alignas(32) float htmp[CPU_MAX_B][32];
        if (mode == 1) {
            const BlockQ4 *gu_hi4 = (const BlockQ4 *)(base + PROG_GU_HI4_OFF);
            if (p->use_q4[u]) {
                for (int k = 0; k < 32; k++)
                    dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                for (int k = 0; k < 32; k++) {
                    float uv[CPU_MAX_B];
                    dot_prog4hi_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                    for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                }
            } else {
                const uint32_t *gu_lo1 = (const uint32_t *)(base + PROG_GU_LO1_OFF);
                for (int k = 0; k < 32; k++)
                    dot_prog5_d(gu_hi4 + (size_t)(r0 + k) * 64, gu_lo1 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
                for (int k = 0; k < 32; k++) {
                    float uv[CPU_MAX_B];
                    dot_prog5_d(gu_hi4 + (size_t)(r0 + k + 512) * 64, gu_lo1 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                    for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
                }
            }
        } else {
            const BlockQ4 *gu_q4 = (const BlockQ4 *)base;
            for (int k = 0; k < 32; k++)
                dot_q4_mtp_d(gu_q4 + (size_t)(r0 + k) * 64, 64, xp, nb, gtmp[k]);
            for (int k = 0; k < 32; k++) {
                float uv[CPU_MAX_B];
                dot_q4_mtp_d(gu_q4 + (size_t)(r0 + k + 512) * 64, 64, xp, nb, uv);
                for (int i = 0; i < nb; i++) htmp[i][k] = fast_silu(gtmp[k][i]) * uv[i];
            }
        }
        for (int i = 0; i < nb; i++) quantize_group32(htmp[i], g, p->hq[u][active_b[i]]);
    }
}

static void run_p2_worker(CpuMoePool *p, int mode) {
    const int n_tiles = p->total_tiles.load(std::memory_order_relaxed);
    const int U = p->U;
    const int B = p->B;
    while (true) {
        int t = p->next_tile.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tiles) break;
        int r0 = (t < 32) ? (t * 57) : (1824 + (t - 32) * 56);
        int nr = (t < 32) ? 57 : 56;
        float acc[CPU_MAX_B][64];
        std::memset(acc, 0, sizeof(acc));
        for (int u = 0; u < U; u++) {
            uint8_t mask = p->tok_mask[u];
            int active_b[CPU_MAX_B];
            const ActQ8 *hp[CPU_MAX_B];
            float ws[CPU_MAX_B];
            int nb = 0;
            for (int b = 0; b < B; b++) {
                if (mask & (1u << b)) { active_b[nb] = b; hp[nb] = &p->hq[u][b]; ws[nb] = p->tok_w[u][b]; nb++; }
            }
            if (nb == 0) continue;
            const uint8_t *base = p->ptrs[u];
            if (mode == 1) {
                const BlockQ4 *dn_hi4 = (const BlockQ4 *)(base + PROG_DN_HI4_OFF);
                if (p->use_q4[u]) {
                    for (int k = 0; k < nr; k++) {
                        float dv[CPU_MAX_B];
                        dot_prog4hi_d(dn_hi4 + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                        for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                    }
                } else {
                    const uint32_t *dn_lo1 = (const uint32_t *)(base + PROG_DN_LO1_OFF);
                    for (int k = 0; k < nr; k++) {
                        float dv[CPU_MAX_B];
                        dot_prog5_d(dn_hi4 + (size_t)(r0 + k) * 16, dn_lo1 + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                        for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                    }
                }
            } else {
                const BlockQ4 *dn = (const BlockQ4 *)(base + FQ4_GU_BYTES);
                for (int k = 0; k < nr; k++) {
                    float dv[CPU_MAX_B];
                    dot_q4_mtp_d(dn + (size_t)(r0 + k) * 16, 16, hp, nb, dv);
                    for (int i = 0; i < nb; i++) acc[active_b[i]][k] += dv[i] * ws[i];
                }
            }
        }
        for (int b = 0; b < B; b++) {
            std::memcpy(p->out + (size_t)b * 2048 + r0, acc[b], (size_t)nr * sizeof(float));
        }
    }
}

struct WorkerArg { CpuMoePool *pool; int core_id; int tid; };

static void *cpu_worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    CpuMoePool *p = wa->pool;
    int core_id = wa->core_id;
    int tid = wa->tid;
    free(wa);
    if (core_id >= 0) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(core_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    uint64_t seen_gen = 0;
    int idle_spins = 0;
    while (!p->stop.load(std::memory_order_relaxed)) {
        uint64_t g = p->gen.load(std::memory_order_acquire);
        if (g == seen_gen) {
            if (++idle_spins < 20000) _mm_pause();
            else sched_yield();
            continue;
        }
        seen_gen = g;
        idle_spins = 0;
        int m = p->mode.load(std::memory_order_relaxed);
        int ph = p->phase.load(std::memory_order_relaxed);
        if (m == 3) run_repack_load_worker(p);
        else if (m == 4) run_repack_promo_worker(p);
        else if (m == 5) run_repack_hi4_to_soa_q4_worker(p);
        else if (m == 6) run_prefill_worker(p, tid);
        else if (m == 7) run_pread_worker(p);
        else if (ph == 1) run_p1_worker(p, m);
        else run_p2_worker(p, m);
        p->done_threads.fetch_add(1, std::memory_order_release);
    }
    return nullptr;
}

static void dispatch_pool(CpuMoePool *p, int mode, int phase, int n_tiles) {
    p->mode.store(mode, std::memory_order_relaxed);
    p->phase.store(phase, std::memory_order_relaxed);
    p->next_tile.store(0, std::memory_order_relaxed);
    p->total_tiles.store(n_tiles, std::memory_order_relaxed);
    p->done_threads.store(0, std::memory_order_relaxed);
    p->gen.fetch_add(1, std::memory_order_release);
    if (mode == 3) run_repack_load_worker(p);
    else if (mode == 4) run_repack_promo_worker(p);
    else if (mode == 5) run_repack_hi4_to_soa_q4_worker(p);
    else if (mode == 6) run_prefill_worker(p, 0);
    else if (mode == 7) run_pread_worker(p);
    else if (phase == 1) run_p1_worker(p, mode);
    else run_p2_worker(p, mode);
    while (p->done_threads.load(std::memory_order_acquire) < p->n_threads) _mm_pause();
}

static void run_pool_common(
    CpuMoePool *p, int mode,
    const uint8_t **ptrs, const uint8_t *tok_mask, const float *tok_w_flat,
    const uint8_t *use_q4, int U, int B, const float *x, float *out
) {
    if (U <= 0) {
        std::memset(out, 0, (size_t)B * 2048 * sizeof(float));
        return;
    }
    p->U = U; p->B = B; p->out = out;
    for (int u = 0; u < U; u++) {
        p->ptrs[u] = ptrs[u];
        p->tok_mask[u] = tok_mask[u];
        p->use_q4[u] = use_q4 ? use_q4[u] : 0;
        for (int b = 0; b < CPU_MAX_B; b++) p->tok_w[u][b] = tok_w_flat[u * CPU_MAX_B + b];
    }
    for (int b = 0; b < B; b++) quantize_act_q8(x + (size_t)b * 2048, 2048, p->xq[b]);
    dispatch_pool(p, mode, 1, U * 16);
    dispatch_pool(p, mode, 2, 36);
}

extern "C" {

void *cpu_moe_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 11) n_threads = 11;
    CpuMoePool *p = new CpuMoePool();
    p->n_threads = n_threads;
    for (int t = 0; t < CPU_MAX_THREADS; t++) {
        if (t <= n_threads) {
            if (posix_memalign((void **)&p->pf_thread_out[t], 64, (size_t)CPU_MAX_PF_B * 2048 * sizeof(float)) != 0) {
                fprintf(stderr, "alloc pf_thread_out failed\n"); exit(1);
            }
        } else {
            p->pf_thread_out[t] = nullptr;
        }
    }
    cpu_set_t set0; CPU_ZERO(&set0); CPU_SET(0, &set0);
    pthread_setaffinity_np(pthread_self(), sizeof(set0), &set0);
    for (int t = 0; t < n_threads; t++) {
        WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
        wa->pool = p; wa->core_id = t + 1; wa->tid = t + 1;
        pthread_create(&p->threads[t], nullptr, cpu_worker_main, wa);
    }
    return (void *)p;
}

void cpu_moe_pool_destroy(void *handle) {
    CpuMoePool *p = (CpuMoePool *)handle;
    if (!p) return;
    p->stop.store(1, std::memory_order_release);
    for (int t = 0; t < p->n_threads; t++) pthread_join(p->threads[t], nullptr);
    for (int t = 0; t < CPU_MAX_THREADS; t++) if (p->pf_thread_out[t]) free(p->pf_thread_out[t]);
    cpu_set_t all_set; CPU_ZERO(&all_set);
    for (int c = 0; c < 24; c++) CPU_SET(c, &all_set);
    pthread_setaffinity_np(pthread_self(), sizeof(all_set), &all_set);
    delete p;
}

void cpu_moe_pool_run_prog(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, const uint8_t *use_q4, int U, int B, const float *x, float *out
) {
    run_pool_common((CpuMoePool *)handle, 1, ptrs, tok_mask, tok_w_flat, use_q4, U, B, x, out);
}

void cpu_moe_pool_run_q4(
    void *handle, const uint8_t **ptrs, const uint8_t *tok_mask,
    const float *tok_w_flat, int U, int B, const float *x, float *out
) {
    run_pool_common((CpuMoePool *)handle, 2, ptrs, tok_mask, tok_w_flat, nullptr, U, B, x, out);
}

void cpu_moe_pool_run_prefill(
    void *handle,
    const uint8_t **ptrs, const int *offs, const int *cnts, const uint8_t *use_q4,
    int U, const int *tok_ids, const float *tok_w,
    int P, const float *x, float *out
) {
    CpuMoePool *p = (CpuMoePool *)handle;
    if (U <= 0 || P <= 0) {
        if (P > 0) std::memset(out, 0, (size_t)P * 2048 * sizeof(float));
        return;
    }
    p->pf_ptrs = ptrs; p->pf_off = offs; p->pf_cnt = cnts; p->pf_use_q4 = use_q4;
    p->pf_U = U; p->pf_tok_ids = tok_ids; p->pf_tok_w = tok_w; p->pf_B = P;
    for (int b = 0; b < P; b++) quantize_act_q8(x + (size_t)b * 2048, 2048, p->xq[b]);
    dispatch_pool(p, 6, 0, U);

    // Deterministic merge of thread-local outputs into out[P * 2048]
    const int n_tot = P * 2048;
    const int nt = p->n_threads + 1;
    std::memcpy(out, p->pf_thread_out[0], (size_t)n_tot * sizeof(float));
    for (int t = 1; t < nt; t++) {
        const float *src = p->pf_thread_out[t];
        int i = 0;
        for (; i + 8 <= n_tot; i += 8) {
            __m256 a = _mm256_loadu_ps(out + i);
            __m256 b = _mm256_loadu_ps(src + i);
            _mm256_storeu_ps(out + i, _mm256_add_ps(a, b));
        }
        for (; i < n_tot; i++) out[i] += src[i];
    }
}

void cpu_moe_pool_pread_batch(
    void *handle, int fd, uint8_t **dsts, const uint64_t *offs, const size_t *lens, int n
) {
    if (n <= 0) return;
    CpuMoePool *p = (CpuMoePool *)handle;
    p->pread_fd = fd; p->pread_dsts = dsts; p->pread_offs = offs; p->pread_lens = lens; p->pread_n = n;
    dispatch_pool(p, 7, 0, n);
}

void cpu_repack_soa_to_prog_parallel(void *handle, const uint8_t *src_soa, uint8_t *dst_prog, int n_experts) {
    CpuMoePool *p = (CpuMoePool *)handle;
    p->repack_src = src_soa; p->repack_dst = dst_prog; p->repack_n = n_experts;
    dispatch_pool(p, 3, 0, n_experts);
}

void cpu_repack_prog_to_soa_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa) {
    CpuMoePool *p = (CpuMoePool *)handle;
    p->repack_src = src_prog; p->repack_dst = dst_soa; p->repack_n = 1;
    dispatch_pool(p, 4, 0, 48);
}

void cpu_repack_prog_hi4_to_soa_q4_parallel(void *handle, const uint8_t *src_prog, uint8_t *dst_soa_q4) {
    CpuMoePool *p = (CpuMoePool *)handle;
    p->repack_src = src_prog; p->repack_dst = dst_soa_q4; p->repack_n = 1;
    dispatch_pool(p, 5, 0, 48);
}

void cpu_repack_soa_to_blockq4(const uint8_t *src_soa, uint8_t *dst_blockq4) {
    auto pack_mat = [](const uint8_t *q4, const uint16_t *sc, BlockQ4 *out, int N) {
        for (int i = 0; i < N; i++) {
            std::memcpy(out[i].q4, q4 + (size_t)i * 16, 16);
            out[i].sc = sc[i];
        }
    };
    pack_mat(src_soa + INT4_GU_Q4_OFF, (const uint16_t *)(src_soa + INT4_GU_SC_OFF), (BlockQ4 *)dst_blockq4, 1024 * 64);
    pack_mat(src_soa + INT4_DN_Q4_OFF, (const uint16_t *)(src_soa + INT4_DN_SC_OFF), (BlockQ4 *)(dst_blockq4 + FQ4_GU_BYTES), 2048 * 16);
}

void cpu_repack_blockq4_to_soa(const uint8_t *src_blockq4, uint8_t *dst_soa) {
    auto unpack_mat = [](const BlockQ4 *in, uint8_t *q4, uint16_t *sc, int N) {
        for (int i = 0; i < N; i++) {
            std::memcpy(q4 + (size_t)i * 16, in[i].q4, 16);
            sc[i] = in[i].sc;
        }
    };
    unpack_mat((const BlockQ4 *)src_blockq4, dst_soa + INT4_GU_Q4_OFF, (uint16_t *)(dst_soa + INT4_GU_SC_OFF), 1024 * 64);
    unpack_mat((const BlockQ4 *)(src_blockq4 + FQ4_GU_BYTES), dst_soa + INT4_DN_Q4_OFF, (uint16_t *)(dst_soa + INT4_DN_SC_OFF), 2048 * 16);
}

}  // extern "C"
